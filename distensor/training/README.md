# Training Module

The `distensor.training` module implements high-level orchestration for distributed training. It acts as the "conductor," coordinating data flow, pipeline schedules, and synchronization across the worker mesh.

## Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           User Process (Driver)                              │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                              Trainer                                    │ │
│  │    - High-level API: fit(), train_step()                               │ │
│  │    - Manages training loop, checkpointing, callbacks                   │ │
│  │    - Coordinates topology assignment via Hub                           │ │
│  └─────────────────────────┬───────────────────────────────────────────────┘ │
│                            │                                                 │
│      ┌─────────────────────┼─────────────────────┐                          │
│      ▼                     ▼                     ▼                          │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐                 │
│  │PipelineScheduler│ │LabelDistributor│  │  ShardLoader   │                 │
│  │  GPipe / 1F1B  │  │ Stream labels  │  │ Dist. weights  │                 │
│  │  TP-aware      │  │ to last stage  │  │ TP sharding    │                 │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘                 │
│          │                   │                   │                          │
│          └───────────────────┴───────────────────┘                          │
│                              │                                              │
│                        gRPC (ClientManager)                                  │
└──────────────────────────────┼──────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Worker Nodes (Mesh)                                  │
│                                                                              │
│   ┌────────────────┐  ┌────────────────┐  ┌────────────────┐                │
│   │   ModelShard   │  │   ModelShard   │  │   ModelShard   │    ...         │
│   │  Stage 0       │  │  Stage 1       │  │  Stage N       │                │
│   │  TP rank 0     │  │  TP rank 0     │  │  TP rank 0     │                │
│   └───────┬────────┘  └───────┬────────┘  └───────┬────────┘                │
│           │                   │                   │                          │
│           └───────────────────┴───────────────────┘                          │
│                               │                                              │
│                    P2P Sync (TP AllReduce, DP AllReduce)                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Components

| Component | File | Purpose |
|-----------|------|---------|
| `Trainer` | `trainer.py` | Main entry point; manages training loop, checkpointing, hub integration |
| `PipelineScheduler` | `scheduler.py` | Executes pipeline schedules (GPipe, 1F1B); routes activations per-TP-rank |
| `ShardLoader` | `shard_loader.py` | Distributes model shards to workers with TP weight slicing |
| `LabelDistributor` | `label_dist.py` | Streams labels to last-stage workers for local loss computation |
| `ExecutionPlan` | `plan.py` | Immutable compile-time decisions (algorithms, invariants, input policy) |
| `LossConfig` | `loss.py` | Serializable loss configuration with custom loss registry |
| `TrainingCallback` | `hooks.py` | Extension points for training events (logging, early stopping) |

### Algorithm Registries (algorithms/)

| Registry | File | Purpose |
|----------|------|---------|
| `PipelineScheduleCompiler` | `algorithms/pipeline.py` | Pluggable schedule algorithms (GPipe, 1F1B, Interleaved) |
| `OptimizerStrategy` | `algorithms/optimizer.py` | Optimizer distribution (DP, ZeRO-1/2/3) |
| `CommAlgorithm` | `algorithms/comm.py` | AllReduce algorithms (ring, tree, butterfly, etc.) |

---

## Execution Flow

### 1. Initialization & Topology Assignment

When you initialize a `Trainer`, it contacts the Hub to request resources. The Hub returns a `TopologyAssignment` which maps worker nodes to `(dp_rank, tp_rank, pp_stage)` coordinates.

### 2. Model Distribution (ShardLoader)

Before training starts, the `ShardLoader`:
1. Traverses your PyTorch model
2. Determines which layer belongs to which Pipeline Stage via `stage_mapping`
3. **Slices parameters for Tensor Parallelism** (shards `nn.Linear` weights based on `TensorParallelSpec`)
4. Builds TP/DP sync configuration (peer endpoints, sync patterns)
5. Sends the model shards and optimizer configuration to workers via gRPC

### 3. The Training Loop (`train_step`)

For each global batch:

1. **Data Parallel Split**: The `Trainer` splits the batch into `dp_degree` chunks
2. **Micro-Batching**: Each DP chunk is further split into `num_micro_batches`
3. **Pipeline Execution**: The `PipelineScheduler` (one per DP replica) executes the schedule:
   - **Forward**: Sends input micro-batches to Stage 0, receives output, sends to Stage 1, etc.
   - **TP Sync**: Workers automatically perform P2P AllReduce for TP layers *during* forward/backward
   - **Backward**: Coordinates backward pass in reverse order
4. **Gradient Accumulation**: Gradients accumulate on workers across micro-batches
5. **DP Gradient Sync**: `SyncGradients` command triggers P2P Ring AllReduce across DP replicas
6. **Optimizer Step**: `OptimizerStepCommand` applies parameter updates on each worker

---

## Communication Patterns (Mermaid Diagrams)

### Full Training Step Architecture

```mermaid
flowchart TB
    subgraph Driver["Driver Process (User)"]
        direction TB
        T[Trainer]
        PS[PipelineScheduler]
        SL[ShardLoader]
        
        T --> PS
        T --> SL
    end
    
    subgraph Stage0["Pipeline Stage 0"]
        W0_TP0["Worker<br/>dp=0, tp=0"]
        W0_TP1["Worker<br/>dp=0, tp=1"]
        W1_TP0["Worker<br/>dp=1, tp=0"]
        W1_TP1["Worker<br/>dp=1, tp=1"]
        
        W0_TP0 <-.->|TP AllReduce| W0_TP1
        W1_TP0 <-.->|TP AllReduce| W1_TP1
        W0_TP0 <-.->|DP AllReduce| W1_TP0
        W0_TP1 <-.->|DP AllReduce| W1_TP1
    end
    
    subgraph Stage1["Pipeline Stage 1"]
        W2_TP0["Worker<br/>dp=0, tp=0"]
        W2_TP1["Worker<br/>dp=0, tp=1"]
        W3_TP0["Worker<br/>dp=1, tp=0"]
        W3_TP1["Worker<br/>dp=1, tp=1"]
        
        W2_TP0 <-.->|TP AllReduce| W2_TP1
        W3_TP0 <-.->|TP AllReduce| W3_TP1
        W2_TP0 <-.->|DP AllReduce| W3_TP0
        W2_TP1 <-.->|DP AllReduce| W3_TP1
    end
    
    PS -->|Forward/Backward| Stage0
    PS -->|Forward/Backward| Stage1
    Stage0 -->|PP Transfer| Stage1
    Stage1 -->|PP Grad Transfer| Stage0
    
    style Driver fill:#e3f2fd
    style Stage0 fill:#e8f5e9
    style Stage1 fill:#fff3e0
```

### Pipeline Schedule Execution (1F1B)

The 1F1B schedule interleaves forward and backward passes to reduce memory footprint.

```mermaid
sequenceDiagram
    participant D as Driver (Scheduler)
    participant S0 as Stage 0
    participant S1 as Stage 1
    participant S2 as Stage 2 (Last)
    
    Note over D,S2: Warmup Phase - Fill Pipeline
    
    rect rgb(200, 230, 200)
        D->>S0: Forward μB0
        S0->>S1: Activation μB0
        S1->>S2: Activation μB0
        Note over S2: Compute loss, start backward
    end
    
    rect rgb(200, 230, 200)
        D->>S0: Forward μB1
        S0->>S1: Activation μB1
        S1->>S2: Activation μB1
    end
    
    Note over D,S2: Steady State - 1F1B
    
    rect rgb(230, 245, 255)
        D->>S0: Forward μB2
        S2->>S1: Gradient μB0
        S1->>S0: Gradient μB0
        Note over S0,S2: Overlap forward and backward
    end
    
    rect rgb(230, 245, 255)
        D->>S0: Forward μB3
        S2->>S1: Gradient μB1
        S1->>S0: Gradient μB1
    end
    
    Note over D,S2: Cooldown Phase - Drain Backwards
    
    rect rgb(255, 220, 220)
        S2->>S1: Gradient μB2
        S1->>S0: Gradient μB2
    end
    
    rect rgb(255, 220, 220)
        S2->>S1: Gradient μB3
        S1->>S0: Gradient μB3
    end
    
    Note over D,S2: DP Sync & Optimizer Step
    
    rect rgb(255, 245, 230)
        D->>S0: SyncGradients
        D->>S1: SyncGradients
        D->>S2: SyncGradients
        Note over S0,S2: Ring AllReduce across DP replicas
    end
    
    rect rgb(240, 240, 255)
        D->>S0: OptimizerStep
        D->>S1: OptimizerStep
        D->>S2: OptimizerStep
    end
```

### TP-Aware Activation Routing

When TP > 1, the scheduler routes activations per `tp_rank` across PP boundaries.

```mermaid
flowchart LR
    subgraph Stage0["Stage 0"]
        direction TB
        S0_TP0["tp_rank=0<br/>output_shard_0"]
        S0_TP1["tp_rank=1<br/>output_shard_1"]
    end
    
    subgraph Stage1["Stage 1"]
        direction TB
        S1_TP0["tp_rank=0<br/>receives shard_0"]
        S1_TP1["tp_rank=1<br/>receives shard_1"]
    end
    
    S0_TP0 -->|PP Transfer| S1_TP0
    S0_TP1 -->|PP Transfer| S1_TP1
    
    S0_TP0 <-.->|TP AllReduce<br/>after row-parallel| S0_TP1
    S1_TP0 <-.->|TP AllReduce<br/>after row-parallel| S1_TP1
    
    style Stage0 fill:#e1f5fe
    style Stage1 fill:#fff3e0
```

### DP Gradient Synchronization

After all micro-batches complete backward, gradients are averaged across DP replicas.

```mermaid
sequenceDiagram
    participant DP0 as DP Replica 0<br/>(pp=0, tp=0)
    participant DP1 as DP Replica 1<br/>(pp=0, tp=0)
    participant DP2 as DP Replica 2<br/>(pp=0, tp=0)
    participant DP3 as DP Replica 3<br/>(pp=0, tp=0)
    
    Note over DP0,DP3: SyncGradients Command Received
    
    rect rgb(240, 240, 255)
        Note over DP0,DP3: Each replica has local gradients
        DP0-->>DP0: grad_local
        DP1-->>DP1: grad_local
        DP2-->>DP2: grad_local
        DP3-->>DP3: grad_local
    end
    
    Note over DP0,DP3: Ring AllReduce (SUM)
    
    rect rgb(230, 255, 230)
        DP0->>DP1: chunk
        DP1->>DP2: chunk
        DP2->>DP3: chunk
        DP3->>DP0: chunk
        Note over DP0,DP3: n-1 reduce-scatter + n-1 all-gather iterations
    end
    
    Note over DP0,DP3: Scale by 1/dp_degree
    
    rect rgb(255, 255, 220)
        DP0-->>DP0: avg_grad = sum_grad / 4
        DP1-->>DP1: avg_grad = sum_grad / 4
        DP2-->>DP2: avg_grad = sum_grad / 4
        DP3-->>DP3: avg_grad = sum_grad / 4
    end
    
    Note over DP0,DP3: ✓ Identical gradients → OptimizerStep
```

### Complete Data Flow

```mermaid
flowchart TB
    subgraph Input["Data Processing (Driver)"]
        A[Global Batch] --> B[Split by DP degree]
        B --> C[Split into Micro-batches]
    end
    
    subgraph Forward["Forward Pass"]
        C --> D[Stage 0 Workers]
        D -->|PP Activation<br/>per tp_rank| E[Stage 1 Workers]
        E -->|PP Activation<br/>per tp_rank| F[Stage N Workers]
        
        D -.->|TP AllReduce<br/>row-parallel layers| D
        E -.->|TP AllReduce<br/>row-parallel layers| E
        F -.->|TP AllReduce<br/>row-parallel layers| F
    end
    
    subgraph Loss["Loss Computation (Last Stage)"]
        F --> G[Receive Labels]
        G --> H[compute_loss with LossConfig]
        H --> I[loss.backward]
    end
    
    subgraph Backward["Backward Pass"]
        I --> J[Stage N Backward]
        J -->|PP Gradient<br/>per tp_rank| K[Stage 1 Backward]
        K -->|PP Gradient<br/>per tp_rank| L[Stage 0 Backward]
        
        J -.->|TP AllReduce<br/>grad sync| J
        K -.->|TP AllReduce<br/>grad sync| K
        L -.->|TP AllReduce<br/>grad sync| L
    end
    
    subgraph Optimizer["Optimizer Step"]
        L --> M[SyncGradients Command]
        M --> N[DP Ring AllReduce]
        N --> O[Scale by 1/dp_degree]
        O --> P[OptimizerStepCommand]
        P --> Q[Apply param.data updates]
        Q --> R[zero_grad]
    end
    
    style D fill:#e1f5fe
    style E fill:#e1f5fe
    style F fill:#e1f5fe
    style N fill:#fff3e0
    style O fill:#fff3e0
```

---

## Design Choices & Production Implications

### Key Design Decisions

| Decision | Rationale | Production Implication |
|----------|-----------|------------------------|
| **Driver-Mediated PP** | Scheduler on driver coordinates PP transfers, simplifying worker logic | Driver is latency-sensitive; ensure low-latency to workers |
| **P2P TP/DP Sync** | Workers sync directly via P2P (no driver), reducing bottleneck | Requires robust connection pool; use port 50053 for P2P |
| **Per-TP-Rank Routing** | Each `tp_rank` receives its own activation shard at PP boundaries | Activation memory scales with `1/tp_degree`; tensor shapes must match |
| **Deferred DP Sync** | Gradients synced only at `optimizer.step()`, not per-layer | Higher memory (all grads stored), but fewer AllReduces |
| **Serializable LossConfig** | Loss configuration sent to workers via proto | Custom losses must be registered with `@register_loss` decorator |
| **Execution Plan Compilation** | Validate topology/algorithms once, execute repeatedly | Catches config errors early; plan is immutable after compile |

### Production Considerations

1. **Pipeline Bubble Overhead**
   - 1F1B reduces bubble vs. GPipe but still has warmup/cooldown phases
   - Micro-batch count should be >> `pp_degree` to amortize bubble
   - Target: `num_micro_batches >= 4 × pp_degree`

2. **TP AllReduce Latency**
   - TP sync is on critical path—blocks every TP-sharded layer
   - Use NVLink/NVSwitch for intra-node TP; InfiniBand for inter-node
   - Monitor `forward_time_ms` for TP overhead

3. **Memory Management**
   - `PipelineScheduler` stores activations for in-flight micro-batches
   - Peak memory: `pp_degree × micro_batch_size × activation_size`
   - 1F1B frees activations earlier than GPipe

4. **Loss at Last Stage Invariant**
   - Loss must be **replicated** across TP ranks at last stage
   - Scheduler validates loss values match (within 1e-5 tolerance)
   - Ensure last layer is row-parallel (Shard dim=1) for AllReduce

5. **Optimizer State Distribution**
   - Currently: Classic DP (replicated optimizer state + gradient AllReduce)
   - ZeRO-1/2/3 strategies are registered but not yet wired to runtime
   - For large models, ZeRO reduces per-worker memory

6. **Failure Handling**
   - `MicroBatchResult.success=False` on worker errors
   - `Trainer` propagates errors via `TrainingError` exception
   - Checkpointing at regular intervals enables recovery

---

## Downstream Integration

### Used By: Node Module (Worker-Side)

The `ModelShard` in `distensor.node.shard` uses training module types:

```python
from distensor.training.loss import LossConfig, compute_loss

# Worker receives LossConfig via proto, creates loss locally
loss_tensor = compute_loss(output, labels, loss_config)
loss_tensor.backward()
```

### Used By: Sandbox Scenarios

User-facing examples in `sandbox/scenarios/` demonstrate integration:

```python
from distensor.training import Trainer, LossConfig

# High-level API
trainer = Trainer(
    model=dist_model,
    optimizer=dist_optimizer,
    hub_endpoint="coordinator:50051",
)
result = trainer.fit(loader, epochs=10)

# Explicit API with custom loss
loss_config = LossConfig(label_smoothing=0.1)
step_result = trainer.train_step(batch, labels, loss_config=loss_config)
```

### Used By: Profiling Module

`distensor.profiling.runner` uses `Trainer` for profiled training runs:

```python
from distensor.training import Trainer
from distensor.profiling import profile_training

result = profile_training(trainer, loader, num_steps=100)
print(result.step_times)
```

### Used By: Sync Module

`WorkerTopology` from `distensor.sync.groups` is created via training compiler:

```python
from distensor.training.compiler import topology_from_assignment

# Convert hub TopologyAssignment to sync WorkerTopology
worker_topology = topology_from_assignment(hub_assignment)
```

---

## Usage Examples

### High-Level API (`Trainer.fit`)

```python
from distensor.training import Trainer

trainer = Trainer(
    model=dist_model,
    optimizer=dist_optimizer,
    hub_endpoint="localhost:50051",
    micro_batch_size=8,
    gradient_accumulation_steps=4,
)

result = trainer.fit(data_loader, epochs=10)
print(f"Final loss: {result.final_loss:.4f}")
```

### Explicit Step-by-Step

```python
for epoch in range(num_epochs):
    for batch in data_loader:
        # Default CrossEntropyLoss
        step_result = trainer.train_step(batch["input_ids"], batch["labels"])
        
        # Or with custom loss configuration
        loss_config = LossConfig(
            loss_type="cross_entropy",
            label_smoothing=0.1,
            class_weights=[1.0, 2.0, 0.5],
        )
        step_result = trainer.train_step(batch["input_ids"], batch["labels"], loss_config)
        
        print(f"Step {step_result.step}: loss={step_result.loss:.4f}")
```

### Custom Serializable Loss

```python
from distensor.training import register_loss, LossConfig
import torch.nn as nn
import torch.nn.functional as F

@register_loss("focal")
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, **kwargs):
        super().__init__()
        self.gamma = gamma
    
    def forward(self, output, target):
        ce = F.cross_entropy(output, target, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

# Use in training (serialized to workers)
config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
result = trainer.train_step(batch, labels, loss_config=config)
```

### Callbacks

```python
from distensor.training import Trainer, LoggingCallback, EarlyStoppingCallback

callbacks = [
    LoggingCallback(log_every_n_steps=10),
    EarlyStoppingCallback(patience=100, min_delta=0.001),
]

trainer = Trainer(
    model=dist_model,
    optimizer=dist_optimizer,
    hub_endpoint="localhost:50051",
    callbacks=callbacks,
)
```

---

## Pipeline Schedules

| Schedule | Description | Memory | Throughput |
|----------|-------------|--------|------------|
| `GPIPE` | All forwards, then all backwards | High (all activations stored) | Lower (full bubble) |
| `ONE_F_ONE_B` | Interleaved forward/backward | Lower (early activation free) | Higher (partial overlap) |
| `INTERLEAVED` | Virtual stages, further reduced bubble | Lowest | Highest (complex) |

---

## Module Structure

```
training/
├── __init__.py         # Public API exports
├── README.md           # This file
├── trainer.py          # Trainer, StepResult, TrainingResult
├── scheduler.py        # PipelineScheduler, GPipe/1F1B execution
├── shard_loader.py     # ShardLoader, extract_optimizer_config
├── label_dist.py       # LabelDistributor
├── optimizer_step.py   # distributed_optimizer_step
├── plan.py             # ExecutionPlan, AlgorithmSelection, PlanInvariants
├── compiler.py         # compile_execution_plan, topology_from_assignment
├── inputs.py           # Input validation, split_batch_across_dp
├── loss.py             # LossConfig, register_loss, compute_loss
├── hooks.py            # TrainingCallback, LoggingCallback, EarlyStoppingCallback
└── algorithms/
    ├── __init__.py     # Algorithm registry exports
    ├── pipeline.py     # GPipeCompiler, OneFOneBCompiler, InterleavedCompiler
    ├── optimizer.py    # ClassicDPStrategy, ZeRO1/2/3Strategy
    └── comm.py         # Ring, Tree, Butterfly, Hierarchical algorithms
```

---

## Proto Messages

| Message | Direction | Purpose |
|---------|-----------|---------|
| `ForwardMicrobatch` | Driver → Worker | Forward pass: activations + optional labels |
| `BackwardMicrobatch` | Driver → Worker | Backward pass: upstream gradients |
| `LoadShardRequest` | Driver → Worker | Model shard + TP/DP sync config |
| `SyncGradients` | Driver → Worker | Trigger DP AllReduce |
| `OptimizerStepCommand` | Driver → Worker | Apply optimizer update |
| `LossConfigProto` | Driver → Worker | Serialized loss configuration |

---

## Testing

Tests live in `tests/training/`:

| File | Coverage |
|------|----------|
| `test_trainer.py` | `Trainer`, `StepResult`, `TrainingResult`, topology setup |
| `test_scheduler.py` | `PipelineScheduler`, GPipe/1F1B, TP-aware routing |
| `test_hooks.py` | `TrainingCallback`, `LoggingCallback`, `EarlyStoppingCallback` |
| `test_label_dist.py` | `LabelDistributor` label streaming |
| `test_optimizer_step.py` | `distributed_optimizer_step` across workers |
| `test_inputs.py` | Input validation, `split_batch_across_dp` |
| `test_dp_semantics.py` | DP gradient averaging correctness |
| `test_tp_sharding.py` | TP weight slicing via `ShardLoader` |

```bash
# Run all training tests
uv run python -m pytest tests/training/ -v

# Run specific test
uv run python -m pytest tests/training/test_trainer.py -v
```
