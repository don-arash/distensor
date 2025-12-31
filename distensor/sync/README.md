# Synchronization Module

Coordinates communication patterns for 4D parallel training (DP × TP × PP × SP).

## Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                       SyncCoordinator                           │
│         (orchestrates all sync operations)                      │
└────────┬─────────────────┬─────────────────┬───────────────────┘
         │                 │                 │
         ▼                 ▼                 ▼
   ┌───────────┐    ┌────────────┐    ┌───────────┐
   │ TP Sync   │    │ PP Transfer│    │ DP Sync   │
   │ AllReduce │    │    P2P     │    │ AllReduce │
   │ 2-8 GPUs  │    │  adjacent  │    │ all DP    │
   │ per layer │    │   stages   │    │ at step() │
   └───────────┘    └────────────┘    └───────────┘
```

## Communication Patterns

| Pattern | When | Latency | Size |
|---------|------|---------|------|
| **TP Sync** | During forward/backward | Critical (<1ms) | Small activations |
| **PP Transfer** | Between stages | Medium (1-10ms) | Micro-batch activations |
| **DP Sync** | At `optimizer.step()` | Tolerant | Full gradients |

---

## Quick Start

```python
from distensor.sync import create_sync_coordinator
from distensor.core.config import ParallelConfig

# Define parallelism strategy
config = ParallelConfig(
    data_parallel=4,      # 4 DP replicas
    tensor_parallel=2,    # 2-way TP sharding
    pipeline_parallel=2,  # 2 pipeline stages
)

# Create coordinator
worker_ids = ["w0", "w1", "w2", "w3", ...]
coordinator = create_sync_coordinator(worker_ids, config)

# TP AllReduce (within tensor parallel group)
result = coordinator.tp_allreduce(
    tensor,
    dp_rank=0,
    pp_stage=0,
    all_tensors=[t0, t1],  # simulation mode
)

# PP Transfer (between pipeline stages)
coordinator.pp_send_activation(activation, micro_batch_id=0, dp_rank=0, tp_rank=0)
received = coordinator.pp_recv_activation(micro_batch_id=0, dp_rank=0, tp_rank=0)

# DP Gradient Sync (at optimizer.step)
synced_grads = coordinator.dp_sync_gradients(
    param_grads={"layer.weight": grad_tensor},
    all_grads=[grads_w0, grads_w1, ...],  # simulation mode
)
```

---

## Design Choices & Production Implications

### Key Design Decisions

| Decision | Rationale | Production Implication |
|----------|-----------|------------------------|
| **Ring AllReduce for TP** | TP groups are small (2-8 GPUs), ring is bandwidth-optimal | Sub-millisecond sync; NVLink/InfiniBand critical |
| **P2P for PP transfers** | Adjacent stages only, async for pipeline overlap | Connection pool per stage pair; backpressure on slow stages |
| **Deferred DP sync** | Gradient sync only at optimizer.step(), not per-layer | Higher memory (store all gradients), but fewer syncs |
| **Simulation mode** | All executors support `all_tensors` for local testing | Test full sync logic without network; CI-friendly |
| **Gradient scaling in DPSyncExecutor** | Always divide by `dp_degree` after AllReduce | Ensures correct learning rate regardless of DP degree |

### Production Considerations

1. **TP AllReduce Latency**
   - TP sync is on the critical path—every layer forward/backward blocks on it
   - Use NVLink/NVSwitch for multi-GPU nodes; InfiniBand for multi-node TP
   - Monitor `tp_allreduce_latency_ms` metric; target <1ms for small activations

2. **PP Buffer Memory**
   - `PPTransferBuffer` stores activations for 1F1B schedule (multiple micro-batches in flight)
   - Default capacity is 8 micro-batches; tune based on pipeline depth
   - Memory pressure: `capacity × micro_batch_size × hidden_dim × sequence_length × 4 bytes`

3. **DP Gradient Bucketing**
   - For large models, use `GradientSynchronizer` with 25MB buckets (default)
   - Bucketing amortizes AllReduce latency across many small gradients
   - Trade-off: larger buckets = fewer AllReduces, but higher peak memory

4. **Connection Management**
   - `CommBackend` lazily creates connections; first sync may be slower
   - For latency-sensitive workloads, warm up connections during job startup
   - Use `CommBackend.close()` to clean up; connections are thread-safe

5. **Failure Modes**
   - `CommunicationError`: Network failure, worker crash, timeout
   - `CollectiveError`: Worker not in group, rank mismatch
   - `ConfigurationError`: Topology mismatch, invalid parallel config
   - All exceptions include context dict for debugging

---

## Communication Diagrams (Mermaid)

### TP AllReduce (Ring Algorithm)

TP AllReduce synchronizes partial outputs across tensor-parallel workers within a layer.

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant R2 as Rank 2
    participant R3 as Rank 3

    Note over R0,R3: Phase 1: Reduce-Scatter (n-1 iterations)
    
    rect rgb(230, 245, 255)
        Note over R0,R3: Iteration 0
        R0->>R1: chunk[0]
        R1->>R2: chunk[1]
        R2->>R3: chunk[2]
        R3->>R0: chunk[3]
        Note over R0,R3: Each rank reduces received chunk
    end
    
    rect rgb(230, 245, 255)
        Note over R0,R3: Iteration 1
        R0->>R1: chunk[3] (reduced)
        R1->>R2: chunk[0] (reduced)
        R2->>R3: chunk[1] (reduced)
        R3->>R0: chunk[2] (reduced)
    end
    
    rect rgb(230, 245, 255)
        Note over R0,R3: Iteration 2
        R0->>R1: chunk[2] (reduced)
        R1->>R2: chunk[3] (reduced)
        R2->>R3: chunk[0] (reduced)
        R3->>R0: chunk[1] (reduced)
    end
    
    Note over R0,R3: Phase 2: All-Gather (n-1 iterations)
    
    rect rgb(255, 245, 230)
        Note over R0,R3: Iteration 0
        R0->>R1: final chunk[1]
        R1->>R2: final chunk[2]
        R2->>R3: final chunk[3]
        R3->>R0: final chunk[0]
    end
    
    rect rgb(255, 245, 230)
        Note over R0,R3: Iteration 1-2
        Note over R0,R3: Continue ring broadcast
    end
    
    Note over R0,R3: ✓ All ranks have identical reduced tensor
```

### PP Transfer (1F1B Schedule)

Pipeline parallelism uses point-to-point transfers between adjacent stages.

```mermaid
sequenceDiagram
    participant S0 as Stage 0<br/>(First)
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3<br/>(Last)

    Note over S0,S3: Forward Phase (F)

    rect rgb(200, 230, 200)
        S0->>S1: μbatch 0 activation
        S1->>S2: μbatch 0 activation
        S2->>S3: μbatch 0 activation
        Note over S3: Compute loss, backward
    end

    rect rgb(200, 230, 200)
        S0->>S1: μbatch 1 activation
        S1->>S2: μbatch 1 activation
        S2->>S3: μbatch 1 activation
    end

    Note over S0,S3: Backward Phase (B)

    rect rgb(255, 220, 220)
        S3->>S2: μbatch 0 gradient
        S2->>S1: μbatch 0 gradient
        S1->>S0: μbatch 0 gradient
    end

    rect rgb(255, 220, 220)
        S3->>S2: μbatch 1 gradient
        S2->>S1: μbatch 1 gradient
        S1->>S0: μbatch 1 gradient
    end

    Note over S0,S3: ✓ All stages have accumulated gradients
```

### DP Gradient Sync (At optimizer.step())

Data-parallel gradient synchronization averages gradients across replicas.

```mermaid
sequenceDiagram
    participant DP0 as DP Replica 0<br/>(tp=0, pp=0)
    participant DP1 as DP Replica 1<br/>(tp=0, pp=0)
    participant DP2 as DP Replica 2<br/>(tp=0, pp=0)
    participant DP3 as DP Replica 3<br/>(tp=0, pp=0)

    Note over DP0,DP3: After backward pass completes

    rect rgb(240, 240, 255)
        Note over DP0,DP3: Each replica has local gradients
        DP0-->>DP0: grad_local_0
        DP1-->>DP1: grad_local_1
        DP2-->>DP2: grad_local_2
        DP3-->>DP3: grad_local_3
    end

    Note over DP0,DP3: AllReduce (SUM) via ring

    rect rgb(230, 255, 230)
        DP0->>DP1: grad chunk
        DP1->>DP2: grad chunk
        DP2->>DP3: grad chunk
        DP3->>DP0: grad chunk
        Note over DP0,DP3: Ring AllReduce iterations...
    end

    Note over DP0,DP3: Scale by 1/dp_degree

    rect rgb(255, 255, 220)
        DP0-->>DP0: avg_grad = sum_grad / 4
        DP1-->>DP1: avg_grad = sum_grad / 4
        DP2-->>DP2: avg_grad = sum_grad / 4
        DP3-->>DP3: avg_grad = sum_grad / 4
    end

    Note over DP0,DP3: ✓ All replicas apply optimizer with identical gradients
```

### Full Training Step (4D Parallelism)

End-to-end communication flow for a single training step.

```mermaid
flowchart TB
    subgraph Input["Input Processing"]
        A[Batch] --> B[Split by DP degree]
        B --> C[Shard by TP degree]
    end

    subgraph Forward["Forward Pass"]
        C --> D[Stage 0 Forward]
        D -->|PP Transfer| E[Stage 1 Forward]
        E -->|PP Transfer| F[Stage 2 Forward]
        F -->|PP Transfer| G[Stage 3 Forward]
        
        D -.->|TP AllReduce| D
        E -.->|TP AllReduce| E
        F -.->|TP AllReduce| F
        G -.->|TP AllReduce| G
    end

    subgraph Loss["Loss Computation"]
        G --> H[Compute Loss]
        H --> I[loss.backward]
    end

    subgraph Backward["Backward Pass"]
        I --> J[Stage 3 Backward]
        J -->|PP Transfer grad| K[Stage 2 Backward]
        K -->|PP Transfer grad| L[Stage 1 Backward]
        L -->|PP Transfer grad| M[Stage 0 Backward]
        
        J -.->|TP AllReduce| J
        K -.->|TP AllReduce| K
        L -.->|TP AllReduce| L
        M -.->|TP AllReduce| M
    end

    subgraph Optimizer["Optimizer Step"]
        M --> N[DP AllReduce gradients]
        N --> O[Scale by 1/dp_degree]
        O --> P[optimizer.step]
        P --> Q[zero_grad]
    end

    style D fill:#e1f5fe
    style E fill:#e1f5fe
    style F fill:#e1f5fe
    style G fill:#e1f5fe
    style N fill:#fff3e0
    style O fill:#fff3e0
```

### Worker Topology (3D Grid)

Workers are organized in a 3D grid: `(dp_rank, tp_rank, pp_stage)`.

```mermaid
graph LR
    subgraph DP0["DP Rank 0"]
        subgraph PP0_0["PP Stage 0"]
            W0["w0<br/>tp=0"]
            W1["w1<br/>tp=1"]
        end
        subgraph PP1_0["PP Stage 1"]
            W4["w4<br/>tp=0"]
            W5["w5<br/>tp=1"]
        end
        PP0_0 -->|activations| PP1_0
    end

    subgraph DP1["DP Rank 1"]
        subgraph PP0_1["PP Stage 0"]
            W2["w2<br/>tp=0"]
            W3["w3<br/>tp=1"]
        end
        subgraph PP1_1["PP Stage 1"]
            W6["w6<br/>tp=0"]
            W7["w7<br/>tp=1"]
        end
        PP0_1 -->|activations| PP1_1
    end

    W0 <-.->|TP sync| W1
    W2 <-.->|TP sync| W3
    W4 <-.->|TP sync| W5
    W6 <-.->|TP sync| W7

    W0 <-.->|DP sync| W2
    W1 <-.->|DP sync| W3
    W4 <-.->|DP sync| W6
    W5 <-.->|DP sync| W7

    style W0 fill:#bbdefb
    style W1 fill:#bbdefb
    style W2 fill:#c8e6c9
    style W3 fill:#c8e6c9
    style W4 fill:#bbdefb
    style W5 fill:#bbdefb
    style W6 fill:#c8e6c9
    style W7 fill:#c8e6c9
```

---

## Architecture

```
                              ┌─────────────────┐
                              │ ParallelConfig  │
                              │ (user config)   │
                              └────────┬────────┘
                                       │
                                       ▼
┌──────────────┐              ┌─────────────────┐              ┌──────────────┐
│DistributedModel│◄──────────│ SyncCoordinator │──────────────►│DistributedOptimizer
│ (forward/bwd)  │            │   (central)     │              │   (step)     │
└──────────────┘              └────────┬────────┘              └──────────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    │                  │                  │
                    ▼                  ▼                  ▼
             ┌────────────┐     ┌────────────┐     ┌────────────┐
             │TPSyncExecutor│   │PPTransferExecutor│ │DPSyncExecutor│
             └──────┬─────┘     └──────┬─────┘     └──────┬─────┘
                    │                  │                  │
                    ▼                  ▼                  ▼
             ┌────────────┐     ┌────────────┐     ┌────────────┐
             │ CommBackend│     │ CommBackend│     │ CommBackend│
             │ (Ring AR)  │     │ (P2P send) │     │ (Ring AR)  │
             └──────┬─────┘     └──────┬─────┘     └──────┬─────┘
                    │                  │                  │
                    └──────────────────┼──────────────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │   P2PManager    │
                              │ (transport)     │
                              └─────────────────┘
```

---

## Module Structure

```
sync/
├── __init__.py        # Public API exports
├── README.md          # This file
├── groups.py          # Worker topology and group definitions
├── tp_sync.py         # TP AllReduce detection and execution
├── pp_transfer.py     # PP activation/gradient transfer
├── dp_sync.py         # DP gradient synchronization
├── coordinator.py     # Central orchestrator
├── ring_allreduce.py  # Ring AllReduce implementation
└── comm_backend.py    # Transport layer integration
```

### File Responsibilities

| File | Purpose | Key Classes |
|------|---------|-------------|
| `groups.py` | Define worker groupings | `WorkerTopology`, `TPGroup`, `PPStage`, `DPGroup` |
| `tp_sync.py` | Detect & execute TP sync | `TPSyncPoint`, `TPSyncExecutor`, `detect_tp_sync_points()` |
| `pp_transfer.py` | Stage-to-stage transfer | `PPTransferBuffer`, `PPTransferExecutor` |
| `dp_sync.py` | Gradient aggregation | `DPSyncExecutor` |
| `coordinator.py` | Orchestration | `SyncCoordinator`, `create_sync_coordinator()` |
| `ring_allreduce.py` | Ring AllReduce algorithm | `ring_allreduce()` |
| `comm_backend.py` | Network transport | `CommBackend`, `DistributedAllReduce`, `DistributedPPTransfer` |

---

## Downstream Integration

The sync module is consumed by multiple components across disTensor:

### 1. ModelShard (node/shard.py)

`ModelShard` uses `TPSyncExecutor` for automatic TP AllReduce during forward/backward.

```python
from distensor.node.shard import ModelShard
from distensor.node.config import ShardMetadata
from distensor.sync.groups import TPGroup, WorkerPosition
from distensor.sync.tp_sync import TPSyncExecutor

# Configure shard with TP sync
tp_group = TPGroup(
    dp_rank=0,
    pp_stage=0,
    workers=(
        WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),
        WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=1, pp_stage=0),
    ),
)
executor = TPSyncExecutor(tp_group=tp_group, algorithm="ring")

shard = ModelShard(
    metadata=ShardMetadata(stage_id=0, is_last_stage=False),
    device="cuda:0",
    tp_executor=executor,
    sync_point_patterns=["layers.*.self_attn.o_proj", "layers.*.mlp.down_proj"],
)

# Forward automatically performs TP AllReduce at sync points
result = shard.forward(input_tensor, micro_batch_id=0)
```

### 2. GradientSynchronizer (optim/grad_sync.py)

`GradientSynchronizer` uses `DPGroup` for bucketed gradient AllReduce.

```python
from distensor.optim.grad_sync import GradientSynchronizer, create_dp_context
from distensor.sync.groups import WorkerTopology

# Get DP group from topology
topology = WorkerTopology.from_worker_ids(worker_ids, config)
dp_group = topology.get_dp_group(tp_rank=0, pp_stage=0)

# Create synchronizer with bucketing
sync = GradientSynchronizer(algorithm="ring", bucket_size_mb=25.0)

# Sync gradients at optimizer.step()
stats = sync.sync_gradients_from_dp_group(model.parameters(), dp_group)
print(f"Synced {stats.num_params} params, norm: {stats.grad_norm_before:.4f} -> {stats.grad_norm_after:.4f}")
```

### 3. Training Compiler (training/compiler.py)

`WorkerTopology` is created from hub topology assignments for execution planning.

```python
from distensor.training.compiler import compile_execution_plan, topology_from_assignment

# Convert hub assignment to sync topology
topology = topology_from_assignment(hub_assignment)

# Compile execution plan (validates topology)
plan = compile_execution_plan(
    job_id="train-001",
    topology=topology,
    micro_batch_size=4,
    grad_accum_steps=8,
)
```

### 4. ComputeService (node/services/compute.py)

Worker compute service uses `TPSyncExecutor` and `ring_allreduce` for distributed sync.

```python
# In ComputeService.SyncGradients handler
from distensor.sync.ring_allreduce import ring_allreduce
from distensor.sync.groups import TPGroup, WorkerPosition

# Execute TP AllReduce with ring algorithm
result = ring_allreduce(
    tensor,
    group_size=tp_degree,
    my_rank=my_tp_rank,
    send_chunk=send_chunk_fn,
    recv_chunk=recv_chunk_fn,
    reduce_op=ReduceOp.SUM,
    sync_id=f"tp_sync_{layer_name}",
)
```

### 5. Hub Sync Service (hub/services/sync.py)

Hub orchestrates distributed sync by coordinating workers via the sync module types.

```python
from distensor.sync.groups import WorkerPosition, WorkerTopology

# Build topology for job
positions = [
    WorkerPosition(worker_id=w.id, dp_rank=..., tp_rank=..., pp_stage=...)
    for w in workers
]
topology = WorkerTopology(parallel_config=config, positions=tuple(positions))

# Use topology to route sync commands to correct workers
dp_group = topology.get_dp_group(tp_rank=0, pp_stage=0)
for worker_pos in dp_group.workers:
    send_sync_command(worker_pos.worker_id, ...)
```

---

## TP Sync Integration

### TPSyncExecutor

The `TPSyncExecutor` supports two execution modes:

1. **Simulation mode**: Provide `all_tensors` from all ranks for local reduction (testing)
2. **Distributed mode**: Use `p2p_managers` to coordinate with peer nodes via gRPC

```python
from distensor.sync.tp_sync import TPSyncExecutor, detect_tp_sync_points
from distensor.sync.groups import TPGroup, WorkerPosition

# Create TP group
tp_group = TPGroup(
    dp_rank=0,
    pp_stage=0,
    workers=(
        WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),
        WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=1, pp_stage=0),
    ),
)

# Simulation mode (for testing)
executor = TPSyncExecutor(tp_group=tp_group, algorithm="ring")
result = executor.allreduce(tensor, all_tensors=[tensor_w0, tensor_w1])

# Distributed mode (with P2P managers)
from distensor.comm import ClientManager

executor = TPSyncExecutor(
    tp_group=tp_group,
    algorithm="ring",
    p2p_managers={0: manager_w0, 1: manager_w1},  # tp_rank -> ClientManager
    my_rank=0,  # This node's TP rank
    tensor_buffer=buffer,  # For receiving chunks
)
result = executor.allreduce(tensor, sync_id="layer_0_attn")
```

### Sync Point Detection

Detect where TP AllReduce should occur based on `TensorParallelSpec`:

```python
from distensor.nn.sharding import ShardingSpec, Shard
from distensor.sync.tp_sync import detect_tp_sync_points

# Row-parallel layers (Shard dim=1) need AllReduce
spec = ShardingSpec(specs={
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # Column-parallel, no sync
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Row-parallel, needs sync
    "layers.*.mlp.up_proj.weight": Shard(dim=0),       # Column-parallel, no sync
    "layers.*.mlp.down_proj.weight": Shard(dim=1),     # Row-parallel, needs sync
})

sync_points = detect_tp_sync_points(spec)
# Returns: [TPSyncPoint("o_proj"), TPSyncPoint("down_proj")]
```

---

## Simulation vs Distributed Mode

### Simulation Mode

Used for testing and single-process development. Pass `all_tensors` with data from all workers:

```python
# Coordinator handles local reduction
result = coordinator.tp_allreduce(
    tensor,
    dp_rank=0,
    pp_stage=0,
    all_tensors=[tensor_w0, tensor_w1],  # Simulate 2 TP workers
)
```

### Distributed Mode

Use `CommBackend` with `P2PManager` for actual network communication:

```python
from distensor.sync import CommBackend
from distensor.comm.p2p import P2PManager

# Setup P2P connections
p2p_manager = P2PManager(local_address="0.0.0.0:5000")
await p2p_manager.connect_to_peer("w1", "peer_host:5001")

# Create backend
backend = CommBackend(
    p2p_manager=p2p_manager,
    worker_addresses={"w0": "host0:5000", "w1": "host1:5000"},
    local_worker_id="w0",
)

# Execute real distributed AllReduce
result = backend.tp_allreduce(tensor, tp_group)
```

---

## Extension Guide

### Adding a New Collective Operation

1. **Define the operation in `comm_backend.py`**:

```python
class DistributedBroadcast:
    """Broadcast from root to all workers."""

    def __init__(self, p2p_manager: P2PManager, worker_addresses: dict[str, str]):
        self.p2p_manager = p2p_manager
        self.worker_addresses = worker_addresses

    def broadcast(
        self,
        tensor: torch.Tensor,
        worker_ids: list[str],
        root_rank: int,
        local_rank: int,
    ) -> torch.Tensor:
        if local_rank == root_rank:
            # Send to all others
            for i, wid in enumerate(worker_ids):
                if i != root_rank:
                    conn = self._get_connection(wid)
                    conn.send(tensor_to_bytes(tensor))
            return tensor
        else:
            # Receive from root
            root_id = worker_ids[root_rank]
            conn = self._get_connection(root_id)
            data = conn.receive()
            return tensor_from_bytes(data)
```

2. **Add method to `CommBackend`**:

```python
def broadcast(self, tensor: torch.Tensor, group: TPGroup | DPGroup, root: int) -> torch.Tensor:
    # Implementation using DistributedBroadcast
    ...
```

3. **Expose via `SyncCoordinator` if needed**:

```python
def tp_broadcast(self, tensor: torch.Tensor, dp_rank: int, pp_stage: int, root: int) -> torch.Tensor:
    tp_group = self.topology.get_tp_group(dp_rank, pp_stage)
    return self.comm_backend.broadcast(tensor, tp_group, root)
```

### Adding a New Parallelism Dimension

To add a new dimension (e.g., Expert Parallelism for MoE):

1. **Extend `groups.py`**:

```python
@dataclass
class EPGroup:
    """Expert Parallel group - workers sharing expert shards."""
    expert_id: int
    worker_ids: list[str]
    size: int = field(init=False)

    def __post_init__(self):
        self.size = len(self.worker_ids)
```

2. **Update `WorkerPosition` and `WorkerTopology`**:

```python
@dataclass
class WorkerPosition:
    dp_rank: int
    tp_rank: int
    pp_stage: int
    ep_rank: int  # New field

class WorkerTopology:
    def get_ep_group(self, dp_rank: int, pp_stage: int, expert_id: int) -> EPGroup:
        ...
```

3. **Create executor** (e.g., `ep_sync.py`):

```python
class EPSyncExecutor:
    """Handles expert-parallel communication (All-to-All for token routing)."""
    ...
```

4. **Update `SyncCoordinator`** to include EP operations.

---

## Integration Points

| Component | Uses | For |
|-----------|------|-----|
| `DistributedModel.forward_backward()` | TP sync, PP transfer | Activation sync during compute |
| `DistributedOptimizer.step()` | DP sync | Gradient aggregation |
| `ModelShard.forward()` | TPSyncExecutor | Automatic TP AllReduce at sync points |
| `ModelShard.optimizer_step()` | DPSyncConfig | Local optimizer with gradient scaling |
| `GradientSynchronizer` | DPGroup, AllReduce | Bucketed gradient sync |
| `primitives/` | AllReduce algorithms | Underlying collective ops |
| `comm/p2p.py` | P2PManager | Network transport |
| `proto/worker.proto` | Message definitions | Wire format |

### DPSyncConfig (Node-Local Gradient Scaling)

When using distributed training, each `ModelShard` is configured with `DPSyncConfig`
to handle gradient scaling for data parallelism:

```python
from distensor.node import ModelShard, DPSyncConfig, OptimizerSpec

# Configure DP synchronization
dp_config = DPSyncConfig(
    dp_rank=0,      # This node's rank in DP group
    dp_degree=4,    # Total DP replicas
)

shard = ModelShard(
    optimizer_spec=OptimizerSpec(optimizer_type="adamw", learning_rate=1e-4),
    dp_sync_config=dp_config,
)

# After backward pass and AllReduce:
shard.scale_gradients(1.0 / dp_config.dp_degree)  # Divides all grads by dp_degree
shard.optimizer_step()  # Applies local optimizer update
```

This design allows each node to:
1. Receive AllReduced gradients (sum across DP replicas)
2. Scale by `1/dp_degree` to get the average
3. Apply local optimizer update with consistent gradients

---

## Testing

```bash
# Run sync module tests
uv run pytest tests/sync/ -v

# Run specific test file
uv run pytest tests/sync/test_coordinator.py -v

# Run all tests via make
make test
```

### Test Structure

```
tests/sync/
├── __init__.py
├── test_groups.py         # WorkerTopology, group tests
├── test_tp_sync.py        # TP sync detection, execution
├── test_tp_allgather.py   # TP AllGather tests
├── test_pp_transfer.py    # PP buffer, transfer tests
├── test_dp_sync.py        # DP gradient sync tests
├── test_coordinator.py    # Integration tests
├── test_ring_allreduce.py # Ring AllReduce algorithm tests
└── test_comm_backend.py   # Serialization tests
```

### Writing New Tests

```python
from absl.testing import absltest
from distensor.sync import create_sync_coordinator
from distensor.core.config import ParallelConfig

class TestMyFeature(absltest.TestCase):
    def setUp(self):
        self.config = ParallelConfig(
            data_parallel=2,
            tensor_parallel=2,
            pipeline_parallel=1,
        )
        self.worker_ids = ["w0", "w1", "w2", "w3"]
        self.coordinator = create_sync_coordinator(self.worker_ids, self.config)

    def test_my_operation(self):
        tensor = torch.randn(10, 10)
        result = self.coordinator.tp_allreduce(
            tensor, dp_rank=0, pp_stage=0, all_tensors=[tensor, tensor]
        )
        # Assertions...
```

---

## Troubleshooting

### Common Issues

**"Worker not found in topology"**
- Ensure worker_ids match between coordinator creation and operation calls
- Check that `ParallelConfig` dimensions multiply to total worker count

**"TP group not found"**
- Verify `dp_rank` and `pp_stage` are valid for your topology
- Check `coordinator.topology.get_tp_group(dp_rank, pp_stage)`

**"PP stage has no next stage"**
- This is expected for the last pipeline stage
- Use `pp_stage.is_last` to check before sending

**Gradient mismatch after DP sync**
- Ensure all DP replicas call `dp_sync_gradients` with same parameter names
- Verify `all_grads` list is ordered consistently across workers

**TimeoutError in ring_allreduce**
- Check network connectivity between workers
- Increase `timeout_seconds` for slow networks
- Monitor `sync_id` in logs to identify stuck operations

### Debug Utilities

```python
# Inspect topology
print(coordinator.topology.to_dict())

# Check group membership
tp_group = coordinator.topology.get_tp_group(dp_rank=0, pp_stage=0)
print(f"TP group workers: {tp_group.worker_ids}")

# Verify sync points
from distensor.sync import detect_tp_sync_points
sync_points = detect_tp_sync_points(spec)
for sp in sync_points:
    print(f"{sp.layer_name}: shard_dim={sp.shard_dim}")

# Coordinator summary
print(coordinator.summary())
```

---

## See Also

- [primitives/README.md](../primitives/README.md) - Low-level collective operations
- [optim/README.md](../optim/README.md) - Distributed optimizer integration
- [comm/README.md](../comm/README.md) - P2P communication layer
- [training/README.md](../training/README.md) - Training loop orchestration
