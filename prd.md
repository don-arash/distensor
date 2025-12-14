# disTensor: Decentralized Distributed Training System

## Technical Product Requirements Document (PRD)

**Version:** 2.1  
**Status:** Draft  
**Last Updated:** December 2024

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Design Philosophy](#2-design-philosophy)
3. [System Overview](#3-system-overview)
4. [Architecture Overview](#4-architecture-overview)
5. [Python Library (`distensor`)](#5-python-library-distensor)
6. [Worker Application](#6-worker-application)
7. [Server Infrastructure](#7-server-infrastructure)
8. [Dashboard & Web Platform](#8-dashboard--web-platform)
9. [Communication Protocol](#9-communication-protocol)
10. [Security & Trust Model](#10-security--trust-model)
11. [Open Source Strategy](#11-open-source-strategy)
12. [Deployment & Operations](#12-deployment--operations)

---

## 1. Executive Summary

disTensor is a decentralized distributed training platform that leverages heterogeneous consumer compute (smartphones, laptops, gaming rigs, workstations) for large-scale machine learning training jobs. The system provides explicit control over 4D parallelism (Data, Tensor, Pipeline, Sequence) while keeping the user's training loop structure intact.

### Core Value Propositions

- **For ML Engineers:** Explicit control over distributed training with familiar PyTorch training loop semantics
- **For Compute Providers:** Monetize idle compute through a worker daemon
- **For the Ecosystem:** Open-source primitives enabling community-driven innovation in distributed systems

### Key Technical Differentiators

- **4D Parallelism First-Class:** DP, TP, PP, SP all explicitly configurable
- **Mesh-Aware Configuration:** Query what's possible before committing
- **Layered Control:** From full auto to manual tensor specs
- **Loss Attribution:** Every result traces back to workers, stages, and data
- **User Owns Training Loop:** System handles distribution, user writes standard PyTorch code

---

## 2. Design Philosophy

### 2.1 Core Principles

| Principle | Description |
|-----------|-------------|
| **Technical User Assumption** | User understands distributed training concepts (DP, TP, PP, micro-batches). System provides control, not magic. |
| **Pre-processed Data** | Data is ready to consume. No transform serialization. disTensor handles distribution, not preprocessing. |
| **User-Side Data Pipeline** | Data loading runs on user's process, streams to workers. Works with local files, extensible to cloud. |
| **Global Batch = Optimization Unit** | Clear semantics: global batch is what optimizer sees. System handles micro-batching and gradient accumulation. |
| **4D Parallelism First-Class** | DP, TP, PP, SP all supported with explicit configuration. |
| **Loss Attribution** | Every loss result traces back to which workers, stages, and data produced it. Essential for debugging. |
| **Layered Control** | Full auto → hints → explicit mapping → manual tensor specs. User chooses their level. |
| **Mesh-Aware Configuration** | User queries what's actually possible before committing. No blind configuration. |

### 2.2 Separation of Concerns

**User Responsibilities:**
- Define model architecture
- Configure parallelism strategy
- Write training loop (forward, backward, optimizer step)
- **Load and stream data** (data pipeline runs on user's process)
- Handle logging, metrics, early stopping

**System Responsibilities:**
- Worker registration and health monitoring
- Job scheduling and assignment
- NAT traversal and P2P connection setup
- Pipeline schedule (1F1B) execution
- Gradient accumulation across micro-batches
- Checkpoint shard coordination
- Worker failure detection and recovery
- Network topology optimization for TP groups
- Keeping the job alive and running
- **Receiving data** from user's process at first PP stage

### 2.3 Training Loop Ownership

The user writes a standard-looking training loop. The system intercepts distributed operations transparently:

```python
for step, batch in enumerate(dataset):
    result = model.forward_backward(batch)  # Distributed execution
    optimizer.step()                         # Gradient sync happens here
    optimizer.zero_grad()
```

The system keeps the job alive, manages workers, handles failures—but the user's code structure remains familiar.

---

## 3. System Overview

### 3.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              disTensor PLATFORM                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────────┐   │
│  │   Python Library │    │  Server Cluster  │    │   Worker Fleet       │   │
│  │   (distensor)    │◄──►│  (Coordinator)   │◄──►│   (Heterogeneous)    │   │
│  └──────────────────┘    └──────────────────┘    └──────────────────────┘   │
│         │                        │                        │                  │
│         │                        ▼                        │                  │
│         │               ┌──────────────────┐              │                  │
│         │               │    Dashboard     │              │                  │
│         │               │   (Web Portal)   │              │                  │
│         │               └──────────────────┘              │                  │
│         │                                                 │                  │
│         └────────────────── P2P Communication ───────────┘                  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Core Workflows

1. **Mesh Discovery Flow:** User queries mesh → Profiles model → Gets feasible configs → Checks availability
2. **Job Submission Flow:** User configures parallelism → System partitions model → Workers receive shards → Training loop executes
3. **Training Execution Flow:** User calls `forward_backward()` → System orchestrates pipeline → Gradients synced on `optimizer.step()`

### 3.3 Compute Topology with 4D Parallelism

```
                         ┌─────────────────────────────┐
                         │   Data Parallel Replicas    │
                         │   (Independent Gradients)   │
                         └─────────────┬───────────────┘
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            │                          │                          │
            ▼                          ▼                          ▼
    ┌───────────────┐          ┌───────────────┐          ┌───────────────┐
    │  DP Replica 0 │          │  DP Replica 1 │          │  DP Replica N │
    │               │          │               │          │               │
    │  ┌─────────┐  │          │  ┌─────────┐  │          │  ┌─────────┐  │
    │  │ PP St 0 │  │          │  │ PP St 0 │  │          │  │ PP St 0 │  │
    │  │ TP: 2   │  │          │  │ TP: 2   │  │          │  │ TP: 2   │  │
    │  └────┬────┘  │          │  └────┬────┘  │          │  └────┬────┘  │
    │       │       │          │       │       │          │       │       │
    │  ┌────▼────┐  │          │  ┌────▼────┐  │          │  ┌────▼────┐  │
    │  │ PP St 1 │  │          │  │ PP St 1 │  │          │  │ PP St 1 │  │
    │  │ TP: 2   │  │          │  │ TP: 2   │  │          │  │ TP: 2   │  │
    │  └─────────┘  │          │  └─────────┘  │          │  └─────────┘  │
    └───────────────┘          └───────────────┘          └───────────────┘
    
    Total Workers = DP × TP × PP = N × 2 × 2
```

---

## 4. Architecture Overview

### 4.1 Two-Fold Architecture

#### A. Server-Side Architecture (Open Source)

| Component | Responsibility |
|-----------|----------------|
| Coordinator Service | Job lifecycle, worker assignment, health monitoring |
| Mesh Manager | Worker inventory, capability tracking, topology optimization |
| Scheduler Service | Job scheduling, feasibility analysis, cost estimation |
| Partition Service | Model partitioning based on config and mesh |
| State Manager | Global training state, checkpoint coordination |
| Billing Service | Usage tracking, payment processing |
| API Gateway | Authentication, rate limiting, request routing |

#### B. Client-Side Architecture (Open Source)

| Component | Responsibility |
|-----------|----------------|
| `distensor` Python Library | User-facing API, training loop integration |
| Worker Daemon | Job execution, P2P communication, resource management |
| Tensor Primitives | AllReduce, AllGather, Scatter implementations |
| Graph Analyzer | PyTorch FX-based model analysis |

### 4.2 Job Lifecycle

```
┌─────────────────────────────────────────────────────────────────────┐
│                         JOB LIFECYCLE                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐      │
│  │  MESH    │───►│ CONFIG   │───►│  JOB     │───►│ TRAINING │      │
│  │ DISCOVERY│    │VALIDATION│    │ CREATION │    │ EXECUTION│      │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘      │
│       │               │               │               │             │
│       ▼               ▼               ▼               ▼             │
│  query_mesh()   check_availability  submit job   forward_backward() │
│  profile_model  query_feasible      assign       optimizer.step()   │
│                                     workers      checkpoint()       │
│                                                                      │
│                         System Keeps Job Alive                       │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ • Worker health monitoring    • Failure detection & recovery  │   │
│  │ • Checkpoint coordination     • Gradient sync orchestration   │   │
│  │ • Pipeline scheduling         • Network topology management   │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 5. Python Library (`distensor`)

### 5.1 Module Structure

```
distensor/
├── __init__.py                 # Public API: ds.init(), ds.ParallelConfig, etc.
├── core/
│   ├── __init__.py
│   ├── session.py              # Session management, mode handling
│   ├── config.py               # ParallelConfig, JobConfig
│   ├── modes.py                # local, local_distributed, sandbox, production
│   └── exceptions.py           # Custom exception hierarchy
├── mesh/
│   ├── __init__.py             # ds.query_mesh(), ds.check_availability()
│   ├── discovery.py            # Mesh querying and capability discovery
│   ├── feasibility.py          # Feasible config analysis
│   ├── cost.py                 # Cost estimation
│   └── profiling.py            # Model profiling against mesh
├── nn/
│   ├── __init__.py             # ds.nn.DistributedModel
│   ├── distributed_model.py    # Main wrapper with forward_backward()
│   ├── sharding/
│   │   ├── __init__.py
│   │   ├── hints.py            # ShardingHints (Level 1)
│   │   ├── stage_mapping.py    # StageMapping (Level 2)
│   │   ├── tensor_spec.py      # TensorParallelSpec (Level 3)
│   │   └── auto.py             # Automatic sharding (Level 0)
│   ├── partition_plan.py       # PartitionPlan with visualization
│   └── analysis.py             # Model analysis and recommendations
├── optim/
│   ├── __init__.py             # ds.optim.DistributedOptimizer
│   ├── distributed.py          # Optimizer wrapper with gradient sync
│   ├── state_dict.py           # Optimizer state synchronization
│   └── schedulers.py           # LR scheduler wrappers
├── data/
│   ├── __init__.py             # ds.data.DataLoader
│   ├── loader.py               # DataLoader with streaming to workers
│   ├── sources.py              # FileSource (local now, cloud later)
│   ├── prefetch.py             # Async prefetching utilities
│   └── batching.py             # Global/micro batch handling
├── results/
│   ├── __init__.py
│   ├── loss_result.py          # LossResult with attribution
│   ├── attribution.py          # Attribution tracing
│   └── diagnostics.py          # Deep debugging utilities
├── graph/
│   ├── __init__.py
│   ├── analyzer.py             # PyTorch FX graph tracer
│   ├── partitioner.py          # Graph partitioning strategies
│   ├── node.py                 # NodeOp definitions
│   └── serialization.py        # Graph serialization for transport
├── primitives/
│   ├── __init__.py
│   ├── base.py                 # CollectiveOp base class
│   ├── allreduce.py            # AllReduce implementations
│   ├── allgather.py            # AllGather implementations
│   ├── scatter.py              # Scatter implementations
│   └── registry.py             # Custom collective registration
├── extensions/
│   ├── __init__.py             # @ds.register_collective, @ds.register_partitioner
│   ├── collective.py           # Custom collective base
│   └── partitioner.py          # Custom partitioner base
├── checkpoint/
│   ├── __init__.py             # ds.save_checkpoint(), ds.load_checkpoint()
│   ├── manager.py              # Checkpoint orchestration
│   └── distributed.py          # Distributed checkpoint strategies
├── weights/
│   ├── __init__.py             # ds.WeightsSource, ds.models.upload()
│   ├── sources.py              # WeightsSource implementations (HF, S3, disTensor)
│   ├── loader.py               # Weight loading and distribution
│   ├── sharding.py             # Tensor sharding logic for TP
│   └── cache.py                # Pre-sharded model cache management
├── comm/
│   ├── __init__.py
│   ├── grpc_client.py          # gRPC client for server communication
│   ├── p2p.py                  # Peer-to-peer communication layer
│   └── messages.py             # Protobuf message definitions
├── profiling/
│   ├── __init__.py             # ds.profile_training()
│   ├── runner.py               # Profiling run execution
│   ├── results.py              # ProfileResult with recommendations
│   └── bottleneck.py           # Bottleneck analysis
└── utils/
    ├── __init__.py
    ├── logging.py              # Structured logging
    └── metrics.py              # Training metrics collection
```

### 5.2 Core APIs

#### 5.2.1 Initialization

**Module: `core/session.py`**

```python
import distensor as ds

ds.init(
    mode="production",  # local, local_distributed, local_workers, sandbox, production
    api_key="...",
    seed=42,            # Optional: reproducibility
)
```

- **Purpose:** Initialize disTensor session with specified mode
- **Modes:**
  - `local`: Single process, simulated distribution (fast iteration)
  - `local_distributed`: Multi-process, real communication logic
  - `local_workers`: Actual worker daemons locally (full stack test)
  - `sandbox`: Real infrastructure, limited scale (free tier)
  - `production`: Full production infrastructure
- **Design Considerations:**
  - Singleton session pattern
  - Mode determines which backends are activated
  - Seed propagated to all workers for reproducibility

#### 5.2.2 Mesh Discovery

**Module: `mesh/discovery.py`**

```python
# What's available?
mesh = ds.query_mesh()
# -> MeshInfo: total_workers, gpu_breakdown, availability_windows

# What can my model do?
model_profile = ds.profile_model(my_model)
# -> ModelProfile: params, memory_requirements, compute_estimates

# What configs are feasible?
options = ds.query_feasible_configs(
    model_profile,
    requirements=ds.Requirements(min_gpu_memory_gb=24),
    budget_per_hour=10.0,
)
# -> List[FeasibleConfig]: configs with throughput/cost estimates

# Is this specific config available now?
availability = ds.check_availability(parallel_config)
# -> Availability: feasible, workers_available, estimated_start_time, issues

# What will it cost?
estimate = ds.estimate_cost(model, parallel_config, num_steps=10000)
# -> CostEstimate: total_cost, duration, breakdown
```

- **Purpose:** Query mesh capabilities before committing to configuration
- **Design Considerations:**
  - Non-blocking queries that don't reserve resources
  - Real-time availability reflects current mesh state
  - Cost estimates based on historical data and current pricing
  - Feasibility analysis considers memory, compute, and network constraints

#### 5.2.3 Parallel Configuration

**Module: `core/config.py`**

```python
parallel = ds.ParallelConfig(
    data_parallel=8,
    tensor_parallel=2,
    pipeline_parallel=4,
    sequence_parallel=1,
    allreduce_op="ring",  # or custom registered op
)

data_loader = ds.data.DataLoader(
    source=ds.data.FileSource("/path/to/preprocessed/data/"),
    global_batch_size=2048,
    micro_batch_size=32,
    prefetch_batches=4,  # Async prefetch to hide I/O latency
)
```

- **Key Classes:**
  - `ParallelConfig`: DP/TP/PP/SP degrees, collective operations
  - `DataLoader`: Data source, batch sizes, prefetch settings
  - `JobConfig`: Additional job settings (packages, timeouts)
- **Design Considerations:**
  - Immutable configs using frozen dataclasses
  - Total workers = DP × TP × PP
  - Global batch divided into micro-batches for pipeline
  - Custom collectives referenced by registered name
  - Data loading runs on user's process, streams to first PP stage

#### 5.2.4 Large Model Initialization

**Module: `nn/distributed_model.py`**

Large models (70B+) cannot be instantiated locally—they won't fit in memory. disTensor provides multiple initialization modes to handle models of any size.

**Initialization Modes:**

```python
# ============================================
# MODE 1: Local Init (Small Models ≤13B)
# ============================================
# Standard flow - model fits in local memory
model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B")
dist_model = ds.nn.DistributedModel(model, parallel_config)


# ============================================
# MODE 2: Reference-Based Init (HuggingFace Models)
# ============================================
# No local model instantiation - just pass the model ID
dist_model = ds.nn.DistributedModel.from_pretrained(
    "meta-llama/Llama-3-70B",
    parallel_config,
    token="hf_...",  # For gated models
)
# Workers download their shards directly from HuggingFace


# ============================================
# MODE 3: Meta Device Init (Large Custom Models)
# ============================================
# Create model structure without allocating memory
from transformers import AutoConfig

config = AutoConfig.from_pretrained("meta-llama/Llama-3-70B")

with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config)
    # Model exists but weights are "meta" tensors (0 bytes)

dist_model = ds.nn.DistributedModel(
    model,
    parallel_config,
    weights_source=ds.WeightsSource.huggingface("meta-llama/Llama-3-70B"),
)


# ============================================
# MODE 4: User-Defined Large Models
# ============================================
# For custom architectures not on HuggingFace

# Define model structure on meta device
class MyLargeModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            MyTransformerLayer(config) for _ in range(config.num_layers)
        ])
        self.head = nn.Linear(config.hidden_size, config.vocab_size)

config = MyConfig(hidden_size=8192, num_layers=80, ...)  # 70B-scale

with torch.device("meta"):
    model = MyLargeModel(config)

# Upload weights to storage (one-time setup)
# Then reference in training
dist_model = ds.nn.DistributedModel(
    model,
    parallel_config,
    weights_source=ds.WeightsSource.s3("s3://my-bucket/my-70b-model/"),
    stage_mapping=ds.StageMapping.from_ranges({
        0: ["embed", "layers.0:20"],
        1: ["layers.20:40"],
        2: ["layers.40:60"],
        3: ["layers.60:80", "head"],
    }),
)
```

**Weight Sources:**

```python
# HuggingFace Hub (most common)
weights_source = ds.WeightsSource.huggingface(
    "meta-llama/Llama-3-70B",
    revision="main",
    token="hf_...",  # For gated models
)

# S3/GCS (for custom models)
weights_source = ds.WeightsSource.s3("s3://my-bucket/my-model/")
weights_source = ds.WeightsSource.gcs("gs://my-bucket/my-model/")

# disTensor Model Cache (pre-sharded, fastest)
weights_source = ds.WeightsSource.distensor("meta-llama/Llama-3-70B")
```

**What Happens Under the Hood:**

1. User calls `from_pretrained()` or wraps a meta-device model
2. disTensor fetches model config (small JSON, ~2KB)
3. Model structure is analyzed locally (works on meta tensors)
4. Partition plan is computed based on parallel config
5. Workers are allocated and receive their assignments
6. Workers download only their shards from the weight source
7. `from_pretrained()` returns once all workers are ready

**Memory on User's Machine:**
- Model structure (meta tensors): ~50-100MB
- Partition plan: ~1MB
- No actual weights ever loaded locally

See **Appendix E: Weight Distribution Architecture** for detailed implementation.

---

#### 5.2.5 Model Sharding (4 Levels)

**Module: `nn/distributed_model.py`**

```python
# Level 0: Full auto
model = ds.nn.DistributedModel(my_model, parallel)

# Level 1: Hints
model = ds.nn.DistributedModel(my_model, parallel, sharding_hints=ds.ShardingHints(
    prefer_tp_layers=["attention", "mlp"],
    prefer_pp_boundaries=["transformer_block"],
    colocate=[["embed_tokens", "lm_head"]],
))

# Level 2: Explicit PP stages
model = ds.nn.DistributedModel(my_model, parallel, stage_mapping=ds.StageMapping.from_ranges({
    0: ["embed_tokens", "layers.0:8"],
    1: ["layers.8:16"],
    2: ["layers.16:24"],
    3: ["layers.24:32", "norm", "lm_head"],
}))

# Level 3: Full manual TP spec
model = ds.nn.DistributedModel(my_model, parallel,
    stage_mapping=stage_mapping,
    tensor_parallel_spec=ds.TensorParallelSpec({
        "layers.*.self_attn.q_proj.weight": ds.Shard(dim=0),
        "layers.*.self_attn.o_proj.weight": ds.Shard(dim=1),
    }),
)

# Inspect what system decided
print(model.partition_plan)
model.partition_plan.visualize()

# Validate before training
analysis = model.analyze()
# -> memory_per_stage, compute_per_stage, balance_scores, warnings, recommendations
```

- **Sharding Levels:**
  - **Level 0 (Auto):** System decides everything based on model analysis
  - **Level 1 (Hints):** User provides preferences, system decides specifics
  - **Level 2 (Stage Mapping):** User defines PP stage boundaries explicitly
  - **Level 3 (Full Manual):** User specifies tensor sharding dimensions
- **Design Considerations:**
  - Each level builds on the previous
  - `partition_plan` is always inspectable regardless of level
  - Analysis provides actionable recommendations
  - Visualization helps debug partition decisions

#### 5.2.6 Training Loop Integration

**Module: `nn/distributed_model.py`**

```python
optimizer = ds.optim.DistributedOptimizer(
    torch.optim.AdamW(model.parameters(), lr=1e-4),
    model=model,
    grad_clip=1.0,
)

# Data loader runs on user's process, streams to first PP stage
data_loader = ds.data.DataLoader(
    source=ds.data.FileSource("/path/to/data/"),
    global_batch_size=2048,
    micro_batch_size=32,
    prefetch_batches=4,
)

for step, batch in enumerate(data_loader):
    # Forward + backward (distributed)
    # Batch is streamed from user's process to first PP stage workers
    result = model.forward_backward(batch)
    
    # Result contains everything
    print(result.loss)              # Aggregated loss
    print(result.gradient_norm)     # Global gradient norm
    print(result.micro_batch_losses)  # Per micro-batch
    print(result.attribution)       # Which workers/stages/data
    
    # Fail fast on problems
    result.raise_if_bad()  # Raises on NaN/Inf
    
    # Optimizer step (gradient sync happens here)
    optimizer.step()
    optimizer.zero_grad()
    
    # Checkpointing
    if step % 1000 == 0:
        ds.save_checkpoint(model, optimizer, path="s3://...")
```

- **Purpose:** Maintain familiar training loop while system handles distribution
- **Key Methods:**
  - `forward_backward(batch)`: Executes distributed forward and backward pass
  - `optimizer.step()`: Triggers gradient synchronization
  - `ds.save_checkpoint()`: Distributed checkpoint save
- **Design Considerations:**
  - User writes standard-looking PyTorch loop
  - System intercepts and orchestrates distributed execution
  - Pipeline scheduling (1F1B) handled internally
  - Gradient accumulation across micro-batches is automatic

#### 5.2.7 Loss Attribution

**Module: `results/attribution.py`**

```python
result = model.forward_backward(batch)

# What produced this loss?
attr = result.attribution
print(attr.dp_replicas_used)        # [0, 1, 2, 3, 4, 5, 6, 7]
print(attr.workers_by_stage)        # {0: [w1, w2], 1: [w3, w4], ...}
print(attr.stage_forward_times)     # {0: 45ms, 1: 38ms, ...}
print(attr.get_bottleneck_stage())  # 3
print(attr.get_all_workers())       # {w1, w2, w3, ...}

# Deep debugging (expensive)
diag = result.get_diagnostics(
    include_gradient_histograms=True,
    include_activation_stats=True,
)
diag.save("debug/step_1000/")
```

- **Purpose:** Trace every result back to its source for debugging
- **Key Classes:**
  - `LossResult`: Aggregated loss with metadata
  - `Attribution`: Worker, stage, and data provenance
  - `Diagnostics`: Deep debugging information
- **Design Considerations:**
  - Attribution is always available (lightweight)
  - Diagnostics are opt-in (expensive)
  - Essential for debugging distributed training issues
  - Identifies bottleneck stages and slow workers

### 5.3 Module Expectations & Design Considerations

#### 5.3.1 `distensor.mesh` - Mesh Discovery

**Module: `mesh/discovery.py`**

- **Purpose:** Query available compute resources and capabilities
- **Design Considerations:**
  - Cache mesh info with configurable TTL
  - Support filtering by capabilities (GPU type, memory, region)
  - Return structured `MeshInfo` with worker breakdown
- **Key Classes:**
  - `MeshInfo`: Total workers, GPU breakdown, availability windows
  - `Requirements`: Min GPU memory, GPU types, regions

**Module: `mesh/feasibility.py`**

- **Purpose:** Analyze which configurations are achievable
- **Design Considerations:**
  - Consider memory requirements per stage
  - Account for activation memory in pipeline
  - Factor in communication overhead
- **Key Classes:**
  - `FeasibleConfig`: Achievable config with throughput/cost estimates
  - `FeasibilityAnalysis`: Detailed breakdown of why configs work or don't

**Module: `mesh/cost.py`**

- **Purpose:** Estimate training costs before committing
- **Design Considerations:**
  - Use historical data for accuracy
  - Factor in compute time, network bandwidth, storage
  - Provide breakdown by resource type
- **Key Classes:**
  - `CostEstimate`: Total cost, duration, detailed breakdown

#### 5.3.2 `distensor.nn` - Neural Network Abstractions

**Module: `nn/distributed_model.py`**

- **Purpose:** Wrap PyTorch models for distributed execution
- **Design Considerations:**
  - Accept any `torch.nn.Module`
  - Support all 4 sharding levels
  - Lazy initialization—partition on first `forward_backward()`
  - Maintain parameter mapping for checkpoint compatibility
- **Key Methods:**
  - `forward_backward(batch) -> LossResult`: Execute distributed training step
  - `analyze() -> Analysis`: Get memory/compute analysis
  - `partition_plan`: Access the computed partition

**Module: `nn/sharding/hints.py`**

- **Purpose:** Level 1 sharding with user preferences
- **Design Considerations:**
  - Layer name patterns for TP preference
  - Module names for PP boundaries
  - Colocation constraints for tied weights
- **Key Classes:**
  - `ShardingHints`: Preferences for auto-partitioner

**Module: `nn/sharding/stage_mapping.py`**

- **Purpose:** Level 2 explicit PP stage assignment
- **Design Considerations:**
  - Range syntax for layer groups (e.g., `layers.0:8`)
  - Validation that mapping covers entire model
  - Automatic handling of residual connections across stages
- **Key Classes:**
  - `StageMapping`: Layer → stage mapping

**Module: `nn/sharding/tensor_spec.py`**

- **Purpose:** Level 3 manual tensor parallel specification
- **Design Considerations:**
  - Glob patterns for weight names
  - Explicit shard dimension specification
  - Validation of TP consistency
- **Key Classes:**
  - `TensorParallelSpec`: Tensor → shard dimension mapping
  - `Shard`: Sharding specification (dimension, replicate)

**Module: `nn/partition_plan.py`**

- **Purpose:** Represent computed partition decisions
- **Design Considerations:**
  - Serializable for transport to workers
  - Visualizable for debugging
  - Contains all information workers need
- **Key Methods:**
  - `visualize()`: ASCII or rich visualization
  - `to_proto()`: Serialize for transport
  - `summary()`: Quick text summary

#### 5.3.3 `distensor.optim` - Distributed Optimization

**Module: `optim/distributed.py`**

- **Purpose:** Wrap PyTorch optimizers for distributed training
- **Design Considerations:**
  - Accept any `torch.optim.Optimizer`
  - Gradient sync on `step()`, not during backward
  - Support gradient clipping before sync
  - ZeRO-style optimizer state partitioning
- **Key Methods:**
  - `step()`: Sync gradients and apply update
  - `zero_grad()`: Clear gradients
  - `state_dict()` / `load_state_dict()`: Checkpoint support

#### 5.3.4 `distensor.data` - Data Loading

**Module: `data/loader.py`**

- **Purpose:** Load data on user's process and stream to first PP stage workers
- **Design Considerations:**
  - **Data pipeline runs entirely on user's end**
  - User's process loads from local filesystem (cloud sources extensible later)
  - Streams batches to first PP stage workers via the communication layer
  - No data handling by workers—they receive ready-to-compute tensors
- **Key Classes:**
  - `DataLoader`: Main data loader with streaming capability
  - `FileSource`: Local filesystem source (extensible to cloud later)

**Module: `data/prefetch.py`**

- **Purpose:** Async prefetching to hide I/O latency
- **Design Considerations:**
  - Background threads load upcoming batches
  - Configurable prefetch depth (`prefetch_batches`)
  - Memory-bounded prefetch queue
  - Overlap I/O with compute and network transfer
- **Key Classes:**
  - `PrefetchQueue`: Thread-safe queue with async loading
  - `PrefetchWorker`: Background loading thread

**Module: `data/batching.py`**

- **Purpose:** Handle batch semantics and micro-batch splitting
- **Design Considerations:**
  - Global batch = what optimizer sees
  - Micro batch = what each forward pass processes
  - Splits global batch into micro-batches for pipeline
  - Shards across DP replicas before streaming
  - Clear semantics: `global_batch_size = micro_batch_size × gradient_accum_steps × DP`

**Data Flow:**

```
User's Process                          Workers
┌─────────────────────────────┐        ┌─────────────────┐
│  FileSource                 │        │  PP Stage 0     │
│  (local filesystem)         │        │  (DP replica 0) │
│           │                 │   ┌───►│  receives data  │
│           ▼                 │   │    └─────────────────┘
│  ┌─────────────────┐        │   │    ┌─────────────────┐
│  │  PrefetchQueue  │        │   │    │  PP Stage 0     │
│  │  (async I/O)    │        │   ├───►│  (DP replica 1) │
│  └────────┬────────┘        │   │    └─────────────────┘
│           │                 │   │           ...
│           ▼                 │   │    ┌─────────────────┐
│  ┌─────────────────┐        │   │    │  PP Stage 0     │
│  │  DataLoader     │────────┼───┘    │  (DP replica N) │
│  │  (batch split)  │ stream │   └───►│  receives data  │
│  └─────────────────┘        │        └─────────────────┘
└─────────────────────────────┘
```

**Why User-Side Data Loading:**
1. **Simplicity**: No credential management for workers
2. **Flexibility**: User controls data loading, transforms, augmentation
3. **Local-first**: Works with local files immediately, no upload required
4. **Extensibility**: Same `FileSource` interface can wrap cloud storage later

#### 5.3.5 `distensor.results` - Training Results

**Module: `results/loss_result.py`**

- **Purpose:** Encapsulate training step results
- **Design Considerations:**
  - Contains aggregated loss, gradient norm, timing
  - Per-micro-batch losses for debugging
  - Attribution for provenance
  - `raise_if_bad()` for fail-fast on NaN/Inf
- **Key Properties:**
  - `loss`: Scalar aggregated loss
  - `gradient_norm`: Global gradient norm
  - `micro_batch_losses`: List of per-micro-batch losses
  - `attribution`: Attribution object
  - `timing`: Detailed timing breakdown

**Module: `results/attribution.py`**

- **Purpose:** Track which workers/stages/data produced results
- **Design Considerations:**
  - Lightweight—always available
  - Worker IDs, stage assignments, timing per stage
  - Methods for finding bottlenecks
- **Key Methods:**
  - `get_bottleneck_stage()`: Identify slowest stage
  - `get_all_workers()`: Set of all participating workers
  - `get_stage_balance()`: Compute imbalance metrics

**Module: `results/diagnostics.py`**

- **Purpose:** Deep debugging information (expensive)
- **Design Considerations:**
  - Opt-in—not collected by default
  - Gradient histograms, activation stats
  - Serializable to disk for offline analysis
- **Key Methods:**
  - `save(path)`: Save diagnostics to disk
  - `load(path)`: Load saved diagnostics

#### 5.3.6 `distensor.graph` - Graph Analysis

**Module: `graph/analyzer.py`**

- **Purpose:** PyTorch FX-based model graph analysis
- **Design Considerations:**
  - Use `torch.fx.symbolic_trace()` for graph extraction
  - Fallback to `make_fx` for non-traceable models
  - Classify nodes by operation type
  - Estimate FLOPS and memory per node
- **Key Classes:**
  - `GraphAnalyzer`: Main analysis entry point
  - `AnalyzedGraph`: Graph with node metadata

**Module: `graph/partitioner.py`**

- **Purpose:** Partition graph based on config and mesh
- **Design Considerations:**
  - Multiple strategies based on sharding level
  - Respect user-provided mappings/hints
  - Minimize communication at cut points
  - Balance compute and memory across workers
- **Key Classes:**
  - `Partitioner`: Abstract partitioner base
  - `AutoPartitioner`: Full auto (Level 0)
  - `HintedPartitioner`: Uses ShardingHints (Level 1)
  - `ExplicitPartitioner`: Uses StageMapping (Level 2+)

#### 5.3.7 `distensor.primitives` - Collective Operations

**Module: `primitives/allreduce.py`**

- **Purpose:** AllReduce implementations for gradient synchronization
- **Design Considerations:**
  - Multiple algorithms: Ring, Tree, Butterfly, Hierarchical
  - Compression support: TopK, quantization
  - Handle heterogeneous workers with dynamic ordering
- **Key Classes:**
  - `RingAllReduce`: Optimal for homogeneous bandwidth
  - `HierarchicalAllReduce`: For mixed network topologies
  - `CompressedAllReduce`: With gradient compression

**Module: `primitives/registry.py`**

- **Purpose:** Register custom collective operations
- **Design Considerations:**
  - Decorator-based registration
  - Custom ops available by name in config
  - Deploy to workers via packages
- **Key Functions:**
  - `register_collective(name)`: Decorator for custom collectives

#### 5.3.8 `distensor.extensions` - Extensibility

**Module: `extensions/collective.py`**

```python
@ds.register_collective("my_allreduce")
class MyAllReduce(ds.primitives.AllReduceOp):
    def execute(self, tensor, participants):
        ...
```

- **Purpose:** Allow users to implement custom collectives
- **Design Considerations:**
  - Clear base class interface
  - Automatic registration and discovery
  - Package-based deployment to workers

**Module: `extensions/partitioner.py`**

```python
@ds.register_partitioner("my_partitioner")
class MyPartitioner(ds.graph.Partitioner):
    def partition(self, graph, topology, config):
        ...
```

- **Purpose:** Allow users to implement custom partitioning strategies
- **Design Considerations:**
  - Access to analyzed graph and mesh topology
  - Must produce valid PartitionPlan
  - Can be used as fallback or primary strategy

#### 5.3.9 `distensor.profiling` - Training Profiling

**Module: `profiling/runner.py`**

```python
profile = ds.profile_training(
    model=model,
    parallel_config=parallel,
    data_loader=data_loader,  # User provides data loader
    num_steps=10,
)

print(profile.actual_throughput)         # 14.2k tokens/sec
print(profile.actual_memory_per_worker)  # {stage_0: 18.3GB, ...}
print(profile.bottleneck)                # "pp_stage_3 (memory bound)"
print(profile.recommendations)           # ["Move lm_head to separate stage", ...]

# Apply recommendations
optimized_model = profile.apply_recommendations(model)
```

- **Purpose:** Profile actual training performance before full run
- **Design Considerations:**
  - Short profiling run on real infrastructure
  - Measure actual throughput, memory, timing
  - Generate actionable recommendations
  - Allow applying recommendations automatically

#### 5.3.10 `distensor.weights` - Weight Distribution

**Module: `weights/sources.py`**

```python
# HuggingFace source
source = ds.WeightsSource.huggingface(
    "meta-llama/Llama-3-70B",
    revision="main",
    token="hf_...",
)

# S3 source (for custom models)
source = ds.WeightsSource.s3(
    "s3://my-bucket/my-model/",
    aws_profile="default",
)

# disTensor cache (pre-sharded, fastest)
source = ds.WeightsSource.distensor("meta-llama/Llama-3-70B")
```

- **Purpose:** Abstract weight sources for large model loading
- **Design Considerations:**
  - Support HuggingFace Hub, S3/GCS, and disTensor cache
  - Workers download only their shards, not full model
  - Credentials passed securely to workers

**Module: `weights/cache.py`**

```python
# Upload custom model to disTensor cache
ds.models.upload(
    source="/local/path/to/model/",
    destination="my-custom-model",
    pre_shard=[
        {"tp": 4, "pp": 4},   # Pre-compute TP=4, PP=4 shards
        {"tp": 2, "pp": 8},   # Also pre-compute TP=2, PP=8
    ],
)

# List cached models
models = ds.models.list()

# Delete cached model
ds.models.delete("my-custom-model")
```

- **Purpose:** Manage pre-sharded model cache for efficient distribution
- **Design Considerations:**
  - Store pre-computed shards for common TP/PP configurations
  - On-demand sharding for uncommon configurations
  - User-uploaded models stored in user's namespace
- **Key Classes:**
  - `ModelCache`: Cache management interface
  - `ShardManifest`: Describes sharding for a configuration

**Module: `weights/sharding.py`**

- **Purpose:** Compute tensor shards for TP distribution
- **Design Considerations:**
  - Shard weights along correct dimension based on layer type
  - Handle replicated weights (LayerNorm, embeddings)
  - Generate manifest file describing sharding
- **Key Functions:**
  - `compute_tp_shards(tensor, dim, tp_degree) -> List[Tensor]`
  - `get_shard_dim(layer_name, model_type) -> int`

---

## 6. Worker Application

### 6.1 Application Structure

```
distensor-worker/
├── daemon/
│   ├── __init__.py
│   ├── main.py                 # Entry point, process management
│   ├── config.py               # Worker configuration
│   ├── registration.py         # Server registration logic
│   └── health.py               # Health monitoring and reporting
├── executor/
│   ├── __init__.py
│   ├── runtime.py              # PyTorch execution runtime
│   ├── pipeline.py             # 1F1B pipeline schedule execution
│   ├── sandbox.py              # Secure execution sandbox
│   └── memory.py               # Memory management
├── compute/
│   ├── __init__.py
│   ├── benchmark.py            # Hardware capability benchmarking
│   ├── device.py               # Device abstraction (CPU/GPU/MPS)
│   └── profiler.py             # Runtime profiling
├── network/
│   ├── __init__.py
│   ├── grpc_server.py          # gRPC server for commands
│   ├── p2p_node.py             # P2P network participation
│   └── bandwidth.py            # Bandwidth measurement
├── storage/
│   ├── __init__.py
│   ├── cache.py                # Model/tensor caching
│   ├── checkpoint.py           # Local checkpoint storage
│   └── cleanup.py              # Disk space management
├── platform/
│   ├── __init__.py
│   ├── windows.py              # Windows-specific adapters
│   ├── macos.py                # macOS-specific adapters
│   ├── linux.py                # Linux-specific adapters
│   └── installer.py            # Platform-specific installation
├── ui/
│   ├── __init__.py
│   ├── tray.py                 # System tray application
│   └── notifications.py        # Desktop notifications
└── proto/
    └── worker.proto            # gRPC service definitions
```

### 6.2 Module Expectations & Design Considerations

#### 6.2.1 `daemon` - Core Daemon Process

**Module: `main.py`**

- **Purpose:** Main entry point and process lifecycle management
- **Design Considerations:**
  - Run as system service (systemd, launchd, Windows Service)
  - Graceful shutdown handling
  - Crash recovery with automatic restart
  - Single instance enforcement
- **CLI Interface:**
  ```
  distensor-worker start [--foreground]
  distensor-worker stop
  distensor-worker status
  distensor-worker register --api-key <key>
  distensor-worker benchmark
  ```

**Module: `registration.py`**

- **Purpose:** Register worker with coordinator server
- **Design Considerations:**
  - Report hardware profile and network capabilities
  - Periodic re-registration for capability updates
  - Handle registration failures gracefully

#### 6.2.2 `executor` - Job Execution

**Module: `runtime.py`**

- **Purpose:** Execute PyTorch operations for training jobs
- **Design Considerations:**
  - Load model shards from partition plan
  - Execute forward/backward passes as directed
  - Participate in collective operations
  - Report execution metrics

**Module: `pipeline.py`**

- **Purpose:** Execute 1F1B pipeline schedule
- **Design Considerations:**
  - Implement 1F1B (one forward one backward) schedule
  - Manage micro-batch queuing
  - Coordinate with other PP stages
  - Handle gradient accumulation

**Module: `sandbox.py`**

- **Purpose:** Secure execution environment
- **Design Considerations:**
  - Isolate job execution from host system
  - No arbitrary code execution
  - Only execute pre-approved operations
  - Resource quotas (CPU, memory, GPU)

#### 6.2.3 `compute` - Hardware Abstraction

**Module: `benchmark.py`**

- **Purpose:** Benchmark worker hardware capabilities
- **Design Considerations:**
  - Standard benchmark suite
  - Report TFLOPS, memory bandwidth
  - Run on first startup and periodically
- **Benchmarks:**
  - `fp32_matmul_tflops`
  - `fp16_matmul_tflops`
  - `memory_bandwidth_gbps`
  - `attention_throughput`

**Module: `device.py`**

- **Purpose:** Unified device abstraction
- **Design Considerations:**
  - Abstract CPU, CUDA, MPS behind common interface
  - Device capability detection
  - Multi-device support
- **Key Classes:**
  - `Device`: Abstract base
  - `CUDADevice`: NVIDIA GPU
  - `MPSDevice`: Apple Metal
  - `CPUDevice`: CPU-only

#### 6.2.4 `network` - Communication

**Module: `p2p_node.py`**

- **Purpose:** Peer-to-peer network node for TP groups
- **Design Considerations:**
  - Direct connections for tensor parallel communication
  - NAT traversal with STUN/TURN fallback
  - Low-latency optimized for TP
  - Connection pooling

---

## 7. Server Infrastructure

### 7.1 Service Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     SERVER INFRASTRUCTURE                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ API Gateway │  │   Auth      │  │  Rate       │             │
│  │   (Kong)    │──│   Service   │──│  Limiter    │             │
│  └──────┬──────┘  └─────────────┘  └─────────────┘             │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                   Service Mesh                           │    │
│  │  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌─────────┐  │    │
│  │  │Coordinator│ │   Mesh    │ │ Partition │ │ State   │  │    │
│  │  │  Service  │ │  Manager  │ │  Service  │ │ Service │  │    │
│  │  └───────────┘ └───────────┘ └───────────┘ └─────────┘  │    │
│  │  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌─────────┐  │    │
│  │  │ Scheduler │ │  Metrics  │ │Checkpoint │ │ Relay   │  │    │
│  │  │  Service  │ │  Service  │ │  Service  │ │ Service │  │    │
│  │  └───────────┘ └───────────┘ └───────────┘ └─────────┘  │    │
│  │  ┌───────────┐ ┌───────────┐                            │    │
│  │  │  Billing  │ │   Cost    │                            │    │
│  │  │  Service  │ │ Estimator │                            │    │
│  │  └───────────┘ └───────────┘                            │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                    Data Layer                            │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐  │    │
│  │  │PostgreSQL│  │  Redis   │  │   S3     │  │InfluxDB │  │    │
│  │  │ (State)  │  │ (Cache)  │  │ (Blobs)  │  │(Metrics)│  │    │
│  │  └──────────┘  └──────────┘  └──────────┘  └─────────┘  │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 Service Expectations & Design Considerations

#### 7.2.1 Mesh Manager Service

- **Purpose:** Track available workers and their capabilities
- **Design Considerations:**
  - Real-time worker inventory
  - Capability indexing for fast queries
  - Geographic and topology awareness
  - Availability window tracking
- **APIs:**
  - `QueryMesh() → MeshInfo`
  - `CheckAvailability(config) → Availability`
  - `GetWorkerTopology(workers) → TopologyInfo`

#### 7.2.2 Coordinator Service

- **Purpose:** Central orchestration of training jobs
- **Design Considerations:**
  - Job lifecycle management
  - Worker assignment and reassignment
  - Failure detection and recovery
  - **Keep job alive** even when user disconnects
- **Key Responsibilities:**
  - Monitor job health continuously
  - Detect worker failures
  - Trigger recovery procedures
  - Maintain training state consistency

#### 7.2.3 Scheduler Service

- **Purpose:** Assign workers to jobs
- **Design Considerations:**
  - Match workers to parallelism requirements
  - Prefer colocated workers for TP groups
  - Consider network topology
  - Fair scheduling across users
- **4D Parallelism Scheduling:**
  - TP groups need low-latency connections
  - PP stages can tolerate higher latency
  - DP replicas are independent

#### 7.2.4 Partition Service

- **Purpose:** Compute model partitioning
- **Design Considerations:**
  - Receive model profile and parallelism config
  - Compute partition plan based on sharding level
  - Optimize for balanced compute/memory
  - Minimize communication overhead

#### 7.2.5 Cost Estimator Service

- **Purpose:** Estimate job costs accurately
- **Design Considerations:**
  - Historical data analysis
  - Real-time pricing
  - Factor in all resources (compute, network, storage)
  - Provide confidence intervals

---

## 8. Dashboard & Web Platform

### 8.1 Feature Overview

#### For Job Submitters

| Feature | Description |
|---------|-------------|
| Mesh Explorer | View available compute, query feasible configs |
| Job Submission | Configure parallelism, submit jobs |
| Job Monitoring | Real-time metrics, loss curves, attribution |
| Checkpoint Management | Download checkpoints, resume training |
| Cost Dashboard | Estimates, actual costs, budget alerts |
| API Key Management | Create/revoke API keys |

#### For Compute Providers

| Feature | Description |
|---------|-------------|
| Worker Management | View connected workers, health status |
| Earnings Dashboard | Track earnings, payment history |
| Availability Settings | Set working hours, resource limits |
| Performance Metrics | Benchmark results, job completion stats |

### 8.2 Technical Architecture

- **Frontend:** React + TypeScript
- **Backend:** FastAPI (Python)
- **Real-time:** WebSocket for live metrics
- **Auth:** OAuth2 + JWT
- **Hosting:** Kubernetes with CDN

### 8.3 Key Pages

| Page | Purpose |
|------|---------|
| `/mesh` | Mesh explorer, feasibility analysis |
| `/jobs` | Job list with filtering |
| `/jobs/:id` | Job detail with attribution view |
| `/jobs/:id/debug` | Deep debugging with diagnostics |
| `/workers` | Worker management |
| `/billing` | Cost tracking, estimates |
| `/settings` | Account, API keys |

---

## 9. Communication Protocol

### 9.1 Protocol Stack

```
┌────────────────────────────────────────┐
│          Application Layer             │
│   (Mesh Queries, Training Ops)         │
├────────────────────────────────────────┤
│          Message Layer                 │
│   (Protobuf Serialization)             │
├────────────────────────────────────────┤
│          Transport Layer               │
│   (gRPC / Direct TCP)                  │
├────────────────────────────────────────┤
│          Security Layer                │
│   (TLS 1.3 / mTLS)                     │
├────────────────────────────────────────┤
│          Network Layer                 │
│   (TCP/IP, UDP for discovery)          │
└────────────────────────────────────────┘
```

### 9.2 Message Types (Protobuf Definitions)

#### Mesh Discovery Messages

```protobuf
message QueryMeshRequest {
  Requirements requirements = 1;
}

message MeshInfo {
  int32 total_workers = 1;
  map<string, int32> gpu_breakdown = 2;  // GPU type → count
  repeated AvailabilityWindow windows = 3;
}

message CheckAvailabilityRequest {
  ParallelConfig config = 1;
}

message Availability {
  bool feasible = 1;
  int32 workers_available = 2;
  int64 estimated_start_time = 3;
  repeated string issues = 4;
}
```

#### Training Messages

```protobuf
message ForwardBackwardRequest {
  string job_id = 1;
  int64 step = 2;
  bytes batch_data = 3;
}

message LossResult {
  float loss = 1;
  float gradient_norm = 2;
  repeated float micro_batch_losses = 3;
  Attribution attribution = 4;
  Timing timing = 5;
}

message Attribution {
  repeated int32 dp_replicas_used = 1;
  map<int32, WorkerList> workers_by_stage = 2;
  map<int32, float> stage_forward_times_ms = 3;
  map<int32, float> stage_backward_times_ms = 4;
}
```

#### Worker Messages

```protobuf
message PipelineCommand {
  oneof command {
    ForwardMicrobatch forward = 1;
    BackwardMicrobatch backward = 2;
    SyncGradients sync = 3;
  }
}

message ForwardMicrobatch {
  int32 micro_batch_id = 1;
  bytes activations = 2;  // From previous stage
}

message BackwardMicrobatch {
  int32 micro_batch_id = 1;
  bytes gradients = 2;  // From next stage
}
```

### 9.3 Communication Patterns

#### Pattern 1: 1F1B Pipeline Schedule

```
Stage 0     Stage 1     Stage 2     Stage 3
   │           │           │           │
   ├──F0──────►│           │           │   Warmup
   ├──F1──────►├──F0──────►│           │
   ├──F2──────►├──F1──────►├──F0──────►│
   │◄──B0──────┤◄──B0──────┤◄──B0──────┤   Steady state: 1F1B
   ├──F3──────►├──F2──────►├──F1──────►│
   │◄──B1──────┤◄──B1──────┤◄──B1──────┤
   │           │◄──B2──────┤◄──B2──────┤   Cooldown
   │           │           │◄──B3──────┤
   │           │           │           │
```

#### Pattern 2: Tensor Parallel AllReduce

```
TP Group (Workers in same PP stage)
    ┌─────────────────────────────────┐
    │  W0 ◄─────AllReduce─────► W1    │
    │   │                        │    │
    │   └──────Ring Reduce───────┘    │
    └─────────────────────────────────┘
```

---

## 10. Security & Trust Model

### 10.1 Threat Model

| Threat | Mitigation |
|--------|------------|
| Malicious Worker | Sandboxed execution, result verification |
| Data Theft | Encrypted tensors, sharded model |
| Model Theft | No single worker has full model |
| MITM Attacks | TLS 1.3, certificate pinning |
| DoS on Coordinator | Rate limiting, DDoS protection |

### 10.2 Security Measures

#### Execution Security

- **Sandboxed Execution:** Workers execute pre-defined operations only
- **No Arbitrary Code:** Only registered extensions (deployed via packages)
- **Resource Isolation:** Jobs isolated from host system

#### Data Security

- **In-Transit Encryption:** TLS 1.3 for all communications
- **At-Rest Encryption:** Checkpoints encrypted with user keys
- **Tensor Sharding:** Model distributed so no single worker has complete model

#### Authentication & Authorization

- **API Keys:** Scoped keys with expiration
- **mTLS:** Mutual TLS for worker ↔ server
- **JWT Tokens:** Short-lived tokens with refresh rotation

---

## 11. Open Source Strategy

### 11.1 Component Licensing

| Component | License | Repository |
|-----------|---------|------------|
| `distensor` Python Library | Apache 2.0 | `distensor/distensor` |
| Worker Daemon | Apache 2.0 | `distensor/worker` |
| Primitives & Algorithms | Apache 2.0 | `distensor/primitives` |
| Server Infrastructure | Proprietary | Private |
| Dashboard | Proprietary | Private |

### 11.2 Repository Structure

```
github.com/distensor/
├── distensor/          # Main Python library
│   ├── src/distensor/
│   ├── tests/
│   ├── docs/
│   └── examples/
├── worker/             # Worker daemon
│   ├── src/
│   ├── platform/
│   └── installers/
├── primitives/         # Standalone primitives library
│   ├── src/
│   └── benchmarks/
├── proto/              # Shared protobuf definitions
│   └── distensor/
└── docs/               # Documentation site
```

### 11.3 Contribution Areas

| Area | Description | Difficulty |
|------|-------------|------------|
| New Collective Algorithms | Implement novel AllReduce variants | Advanced |
| Device Backends | Add support for new hardware (TPU, AMD) | Advanced |
| Compression Methods | New gradient compression techniques | Intermediate |
| Custom Partitioners | New partitioning strategies | Intermediate |
| Platform Support | Windows/macOS/Linux improvements | Beginner-Intermediate |
| Documentation | Tutorials, API docs, examples | Beginner |

---

## 12. Deployment & Operations

### 12.1 Server Deployment

- **Infrastructure:** Kubernetes on AWS/GCP
- **Regions:** Multi-region for latency optimization
- **Scaling:** Horizontal pod autoscaling
- **Observability:**
  - Metrics: Prometheus + Grafana
  - Logging: ELK Stack
  - Tracing: Jaeger
  - Alerting: PagerDuty

### 12.2 Worker Distribution

- **Distribution Channels:**
  - PyPI: `pip install distensor-worker`
  - Homebrew: `brew install distensor-worker`
  - Chocolatey: `choco install distensor-worker`
  - Direct download: Platform-specific installers

### 12.3 Versioning & Compatibility

- **Protocol Versioning:** Major versions for breaking changes
- **Client-Server Compatibility:** Documented support matrix
- **Deprecation Policy:** 6-month notice for breaking changes

---

## Appendix A: Key Data Structures Summary

| Structure | Purpose |
|-----------|---------|
| `ParallelConfig` | DP/TP/PP/SP degrees, collective ops |
| `DataLoader` | User-side data loading with streaming to workers |
| `FileSource` | Local filesystem data source (extensible to cloud) |
| `WeightsSource` | Weight loading source (HuggingFace, S3, disTensor cache) |
| `LoRAConfig` | LoRA fine-tuning configuration (r, alpha, target modules) |
| `ShardingHints` | Guidance for auto-partitioner (Level 1) |
| `StageMapping` | Explicit layer → PP stage mapping (Level 2) |
| `TensorParallelSpec` | Explicit tensor sharding dimensions (Level 3) |
| `LossResult` | Loss + gradient norm + attribution + timing |
| `Attribution` | Workers, stages, data that produced a result |
| `MeshInfo` | Available workers, capabilities |
| `FeasibleConfig` | Achievable config with estimates |
| `CostEstimate` | Predicted cost breakdown |
| `ProfileResult` | Actual measurements from profiling run |
| `PartitionPlan` | Computed sharding decisions |

---

## Appendix B: Local Development Modes

   ```python
# Same training code works in all modes

# Mode 1: Fast iteration (single process, simulated)
ds.init(mode="local")

# Mode 2: Test distributed logic (multi-process, real communication)
ds.init(mode="local_distributed", num_processes=8)
# or: $ distensor run --mode local_distributed --num_processes 8 train.py

# Mode 3: Full stack test (actual worker daemons locally)
ds.init(mode="local_workers", num_workers=4)

# Mode 4: Real infra, limited scale (free tier)
ds.init(mode="sandbox", api_key="...")

# Mode 5: Production
ds.init(mode="production", api_key="...")
```

### Mode Comparison

| Mode | Workers | Communication | Cost | Use Case |
|------|---------|---------------|------|----------|
| `local` | Simulated | None | Free | Fast iteration, debugging |
| `local_distributed` | Processes | Real (local) | Free | Test distributed logic |
| `local_workers` | Real daemons | Real (local) | Free | Full stack testing |
| `sandbox` | Real (cloud) | Real | Limited free | Integration testing |
| `production` | Real (cloud) | Real | Paid | Production training |

---

## Appendix C: Complete Training Example

```python
import torch
import distensor as ds

# Initialize
ds.init(mode="production", api_key="...", seed=42)

# Define model (standard PyTorch)
model = MyTransformerModel()

# Query mesh and configure
mesh = ds.query_mesh()
model_profile = ds.profile_model(model)

feasible = ds.query_feasible_configs(
    model_profile,
    requirements=ds.Requirements(min_gpu_memory_gb=24),
)
print(f"Found {len(feasible)} feasible configs")

# Choose config
parallel = ds.ParallelConfig(
    data_parallel=8,
    tensor_parallel=2,
    pipeline_parallel=4,
)

# Check availability
availability = ds.check_availability(parallel)
if not availability.feasible:
    print(f"Issues: {availability.issues}")
    exit(1)

# Estimate cost
estimate = ds.estimate_cost(model, parallel, num_steps=10000)
print(f"Estimated cost: ${estimate.total_cost:.2f}")
print(f"Estimated duration: {estimate.duration}")

# Create distributed model (Level 1: with hints)
dist_model = ds.nn.DistributedModel(
    model,
    parallel,
    sharding_hints=ds.ShardingHints(
        prefer_tp_layers=["attention", "mlp"],
        prefer_pp_boundaries=["transformer_block"],
    ),
)

# Analyze before training
analysis = dist_model.analyze()
if analysis.warnings:
    print(f"Warnings: {analysis.warnings}")
dist_model.partition_plan.visualize()

# Create optimizer
optimizer = ds.optim.DistributedOptimizer(
    torch.optim.AdamW(dist_model.parameters(), lr=1e-4),
    model=dist_model,
    grad_clip=1.0,
)

# Create data loader (runs on user's process, streams to workers)
data_loader = ds.data.DataLoader(
    source=ds.data.FileSource("/path/to/preprocessed/data/"),
    global_batch_size=2048,
    micro_batch_size=32,
    prefetch_batches=4,  # Async prefetch for performance
)

# Training loop (standard-looking!)
for step, batch in enumerate(data_loader):
    # Batch streamed from user's process → first PP stage workers
    result = dist_model.forward_backward(batch)
    
    # Fail fast on problems
    result.raise_if_bad()
    
    # Log metrics
    if step % 100 == 0:
        print(f"Step {step}: loss={result.loss:.4f}, grad_norm={result.gradient_norm:.4f}")
        print(f"  Bottleneck stage: {result.attribution.get_bottleneck_stage()}")
    
    # Optimizer step (gradient sync happens here)
    optimizer.step()
    optimizer.zero_grad()
    
    # Checkpoint
    if step % 1000 == 0:
        ds.save_checkpoint(dist_model, optimizer, path=f"s3://my-bucket/checkpoints/step_{step}")

print("Training complete!")
```

### Large Model Fine-Tuning Example (70B with LoRA)

```python
import torch
import distensor as ds

# Initialize
ds.init(mode="production", api_key="...", seed=42)

# Configure parallelism for 70B model
# TP=4, PP=4 = 16 workers minimum per DP replica
parallel = ds.ParallelConfig(
    data_parallel=2,      # 2 independent gradient streams
    tensor_parallel=4,    # Shard layers across 4 GPUs
    pipeline_parallel=4,  # 4 pipeline stages
)

# Check availability (need 32 workers: 2 × 4 × 4)
availability = ds.check_availability(parallel)
if not availability.feasible:
    print(f"Need {availability.workers_required} workers")
    print(f"Available: {availability.workers_available}")
    print(f"Issues: {availability.issues}")
    exit(1)

# Create distributed model - NO local weight loading
# Model is 70B, won't fit locally - workers download their shards
dist_model = ds.nn.DistributedModel.from_pretrained(
    "meta-llama/Llama-3-70B",
    parallel,
    lora=ds.LoRAConfig(
        r=16,
        alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ),
    token="hf_...",  # HuggingFace token for gated model
)
# Under the hood:
# 1. Fetches config.json from HuggingFace (~2KB)
# 2. Checks disTensor cache for pre-sharded tp4_pp4 weights
# 3. Allocates 32 workers
# 4. Each worker downloads its shard (~8.75GB each, not 140GB)
# 5. Returns when all workers ready (~3-5 minutes)

# Cost estimate
estimate = ds.estimate_cost(dist_model, parallel, num_steps=1000)
print(f"Estimated cost: ${estimate.total_cost:.2f}")

# Create optimizer (only LoRA parameters are trainable)
optimizer = ds.optim.DistributedOptimizer(
    torch.optim.AdamW(dist_model.parameters(), lr=2e-5),
    model=dist_model,
    grad_clip=1.0,
)

# Data loader
data_loader = ds.data.DataLoader(
    source=ds.data.FileSource("/path/to/instruction-data/"),
    global_batch_size=128,
    micro_batch_size=4,
)

# Training loop
for step, batch in enumerate(data_loader):
    result = dist_model.forward_backward(batch)
    result.raise_if_bad()
    
    if step % 10 == 0:
        print(f"Step {step}: loss={result.loss:.4f}")
    
    optimizer.step()
    optimizer.zero_grad()

# Save LoRA weights only (small, ~100MB)
ds.save_checkpoint(dist_model, optimizer, path="s3://my-bucket/llama70b-lora/")
print("Fine-tuning complete!")
```

### User-Defined Large Model Example

```python
import torch
import torch.nn as nn
import distensor as ds

ds.init(mode="production", api_key="...")

# Define custom large model architecture
class MyLargeTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        self.norm = nn.LayerNorm(config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
    
    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.head(x)

# Model config (70B scale)
config = MyConfig(
    vocab_size=128256,
    hidden_size=8192,
    num_layers=80,
    num_heads=64,
    intermediate_size=28672,
)

# Initialize on meta device - NO memory allocated
with torch.device("meta"):
    model = MyLargeTransformer(config)

# First time: Upload weights to disTensor (one-time, ~30 min for 70B)
# ds.models.upload(
#     source="/local/path/to/my-model-weights/",
#     destination="my-custom-70b",
#     pre_shard=[{"tp": 4, "pp": 4}],  # Pre-compute shards
# )

# Training: Reference uploaded weights
parallel = ds.ParallelConfig(
    data_parallel=1,
    tensor_parallel=4,
    pipeline_parallel=4,
)

dist_model = ds.nn.DistributedModel(
    model,
    parallel,
    weights_source=ds.WeightsSource.distensor("my-custom-70b"),
    stage_mapping=ds.StageMapping.from_ranges({
        0: ["embed", "layers.0:20"],
        1: ["layers.20:40"],
        2: ["layers.40:60"],
        3: ["layers.60:80", "norm", "head"],
    }),
)

# Workers download pre-sharded weights from disTensor cache
# Training proceeds as normal...
```

---

## Appendix D: Data Pipeline Architecture

### Overview

The data pipeline runs entirely on the **user's process**, not on workers. The user loads data from their local filesystem (or cloud storage in the future) and streams batches to the first pipeline stage workers.

### Why User-Side Data Loading?

| Benefit | Description |
|---------|-------------|
| **Local-first** | Works immediately with local files, no upload required |
| **User control** | User controls data loading, can use custom logic |
| **No credentials** | Workers don't need access to user's data sources |
| **Familiar pattern** | Similar to standard PyTorch DataLoader usage |
| **Extensible** | Same interface supports local files now, cloud later |

### Data Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           USER'S PROCESS                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                      │
│  │ FileSource  │───►│ Prefetch    │───►│ DataLoader  │                      │
│  │ (local fs)  │    │ Queue       │    │ (batching)  │                      │
│  └─────────────┘    └─────────────┘    └──────┬──────┘                      │
│                                               │                              │
│                                     ┌─────────┴─────────┐                   │
│                                     │  Micro-batch      │                   │
│                                     │  Splitting &      │                   │
│                                     │  DP Sharding      │                   │
│                                     └─────────┬─────────┘                   │
│                                               │                              │
└───────────────────────────────────────────────┼──────────────────────────────┘
                                                │
                    ┌───────────────────────────┼───────────────────────────┐
                    │                           │                           │
                    ▼                           ▼                           ▼
            ┌───────────────┐           ┌───────────────┐           ┌───────────────┐
            │  PP Stage 0   │           │  PP Stage 0   │           │  PP Stage 0   │
            │  DP Replica 0 │           │  DP Replica 1 │           │  DP Replica N │
            │  (receives    │           │  (receives    │           │  (receives    │
            │   micro-batch)│           │   micro-batch)│           │   micro-batch)│
            └───────┬───────┘           └───────┬───────┘           └───────┬───────┘
                    │                           │                           │
                    ▼                           ▼                           ▼
            ┌───────────────┐           ┌───────────────┐           ┌───────────────┐
            │  PP Stage 1   │           │  PP Stage 1   │           │  PP Stage 1   │
            └───────────────┘           └───────────────┘           └───────────────┘
                    │                           │                           │
                   ...                         ...                         ...
```

### Key Components

#### FileSource

```python
# Current: Local filesystem
source = ds.data.FileSource("/path/to/data/")

# Future: Same interface, different backends
source = ds.data.FileSource("s3://bucket/data/")  # S3
source = ds.data.FileSource("gs://bucket/data/")  # GCS
source = ds.data.FileSource("hf://dataset/name")  # HuggingFace
```

#### DataLoader

```python
data_loader = ds.data.DataLoader(
    source=source,
    global_batch_size=2048,     # Total samples per optimization step
    micro_batch_size=32,        # Samples per forward pass
    prefetch_batches=4,         # Async prefetch depth
    num_workers=4,              # Parallel I/O workers
    shuffle=True,               # Shuffle data
    seed=42,                    # Reproducibility
)
```

#### Batch Semantics

```
global_batch_size = 2048
micro_batch_size = 32
data_parallel = 8

Per optimization step:
├── Global batch: 2048 samples
├── Per DP replica: 2048 / 8 = 256 samples
├── Micro-batches per replica: 256 / 32 = 8 micro-batches
└── Total micro-batches: 8 × 8 = 64 micro-batches pipelined
```

### Prefetching

The data loader prefetches batches asynchronously to hide I/O latency:

```
Timeline:
├── Batch N:     [Load]──────────►[Stream]──────────►[Compute on workers]
├── Batch N+1:          [Load]──────────►[Stream]──────────►[Compute...]
├── Batch N+2:                 [Load]──────────►[Stream]──────────►
└── ...

With prefetch_batches=4, up to 4 batches are loaded ahead of consumption.
```

### Streaming to Workers

When `model.forward_backward(batch)` is called:

1. DataLoader has already prefetched the batch
2. Batch is split into micro-batches
3. Micro-batches are sharded across DP replicas
4. Each shard is streamed to its PP Stage 0 worker
5. Workers process and forward activations through the pipeline

### Checkpoint Compatibility

The DataLoader tracks its position for checkpoint/resume:

```python
# Save checkpoint includes data position
ds.save_checkpoint(model, optimizer, data_loader, path="checkpoint/")

# Resume from checkpoint
ds.load_checkpoint(model, optimizer, data_loader, path="checkpoint/")
# DataLoader resumes from correct position
```

---

## Appendix E: Weight Distribution Architecture

### Overview

Large models (70B+) cannot fit in user's local memory. disTensor uses a **pre-sharded model storage** architecture where workers download only their specific tensor shards, not full model files.

### The Problem with Naive Weight Loading

HuggingFace models are stored in safetensor files that contain multiple tensors:

```
model-00001-of-00030.safetensors (~5GB)
├── model.embed_tokens.weight          [128256, 8192]
├── model.layers.0.self_attn.q_proj.weight   [8192, 8192]
├── model.layers.0.self_attn.k_proj.weight   [1024, 8192]
├── ... (more layer 0-3 weights)
```

**Naive approach problems:**
- Worker A needs `layers.0` with TP shard 0
- Worker B needs `layers.0` with TP shard 1
- Both download the same 5GB file, extract different slices, discard 75%
- For 32 workers training 70B model: 4.5TB downloaded instead of 140GB

### Pre-Sharded Model Storage (disTensor Solution)

disTensor maintains a model cache with pre-computed shards for common parallelism configurations:

```
disTensor Model Cache (ds://models/)
│
├── meta-llama/Llama-3-70B/
│   ├── config.json                    # Model configuration
│   ├── tokenizer/                     # Tokenizer files
│   │
│   └── shards/
│       ├── tp4_pp4/                   # Pre-sharded for TP=4, PP=4
│       │   ├── manifest.json          # Shard metadata
│       │   ├── pp0_tp0.safetensors    # Layers 0-20, TP slice 0 (~8.75GB)
│       │   ├── pp0_tp1.safetensors    # Layers 0-20, TP slice 1
│       │   ├── pp0_tp2.safetensors    # Layers 0-20, TP slice 2
│       │   ├── pp0_tp3.safetensors    # Layers 0-20, TP slice 3
│       │   ├── pp1_tp0.safetensors    # Layers 20-40, TP slice 0
│       │   ├── pp1_tp1.safetensors
│       │   └── ...                    # (16 files total for TP=4, PP=4)
│       │
│       ├── tp2_pp8/                   # Pre-sharded for TP=2, PP=8
│       │   └── ...
│       │
│       └── tp8_pp2/                   # Pre-sharded for TP=8, PP=2
│           └── ...
│
├── mistralai/Mistral-7B/
│   └── shards/
│       └── ...
│
└── user-uploads/
    └── {user_id}/{model_name}/        # User-uploaded custom models
        └── shards/
            └── ...
```

### Weight Distribution Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         WEIGHT DISTRIBUTION FLOW                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  User's Machine                 disTensor Server              Model Cache    │
│       │                              │                             │         │
│       │ ① from_pretrained()          │                             │         │
│       │  "meta-llama/Llama-3-70B"    │                             │         │
│       │  TP=4, PP=4                  │                             │         │
│       │─────────────────────────────►│                             │         │
│       │                              │                             │         │
│       │                              │ ② Check cache               │         │
│       │                              │────────────────────────────►│         │
│       │                              │                             │         │
│       │                              │ ③ Shards exist?             │         │
│       │                              │◄────────────────────────────│         │
│       │                              │   YES: tp4_pp4/ ready       │         │
│       │                              │                             │         │
│       │                              │ ④ Allocate 16 workers       │         │
│       │                              │   (TP=4 × PP=4)             │         │
│       │                              │                             │         │
│       │                              │         Workers             │         │
│       │                              │            │                │         │
│       │                              │ ⑤ Assign  │                │         │
│       │                              │───────────┼───────────────►│         │
│       │                              │            │                │         │
│       │                              │            │ ⑥ Each worker  │         │
│       │                              │            │    downloads   │         │
│       │                              │            │    ONE file    │         │
│       │                              │            │◄───────────────│         │
│       │                              │            │ pp{X}_tp{Y}.   │         │
│       │                              │            │ safetensors    │         │
│       │                              │            │                │         │
│       │ ⑦ Return handle              │◄───────────┼────────────────│         │
│       │◄─────────────────────────────│  "Ready"   │                │         │
│       │                              │            │                │         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Cache Miss: On-Demand Sharding

When a parallelism configuration doesn't exist in cache:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ON-DEMAND SHARDING FLOW                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  disTensor Server                  Shard Service              HuggingFace   │
│       │                                 │                          │         │
│       │ Cache miss for TP=3, PP=5       │                          │         │
│       │────────────────────────────────►│                          │         │
│       │                                 │                          │         │
│       │                                 │ Download original        │         │
│       │                                 │─────────────────────────►│         │
│       │                                 │                          │         │
│       │                                 │◄─────────────────────────│         │
│       │                                 │  model-*.safetensors     │         │
│       │                                 │                          │         │
│       │                                 │ Compute shards:          │         │
│       │                                 │ - Split by PP stages     │         │
│       │                                 │ - Slice by TP dimension  │         │
│       │                                 │                          │         │
│       │                                 │ Save to cache:           │         │
│       │                                 │ tp3_pp5/pp{X}_tp{Y}.safetensors    │
│       │                                 │                          │         │
│       │◄────────────────────────────────│ Shards ready             │         │
│       │                                 │                          │         │
│       │ Proceed with worker assignment  │                          │         │
│       │                                 │                          │         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### User-Defined Model Upload

Users can upload custom models to disTensor for efficient sharded distribution:

```python
# One-time upload of custom model
upload_result = ds.models.upload(
    source="/local/path/to/my-70b-model/",  # Local safetensors/pytorch files
    destination="my-custom-70b",             # Name in disTensor
    pre_shard=[                              # Pre-compute common configs
        {"tp": 4, "pp": 4},
        {"tp": 2, "pp": 8},
    ],
)
# -> Uploads weights, computes shards, stores in user's model space
# -> ds://models/user-uploads/{user_id}/my-custom-70b/

# Use in training
dist_model = ds.nn.DistributedModel(
    model,  # Meta-device model structure
    parallel_config,
    weights_source=ds.WeightsSource.distensor("my-custom-70b"),
)
```

**Upload flow:**
1. User uploads original weights (once, ~140GB for 70B model)
2. disTensor computes requested shards in background
3. Shards stored in user's model space
4. Future training jobs use pre-sharded versions

### Shard File Format

Each shard file is a standard safetensors file containing only the tensors for that worker:

```python
# pp0_tp0.safetensors for Llama-70B with TP=4, PP=4 contains:
{
    # Embedding (replicated across TP, only in PP stage 0)
    "model.embed_tokens.weight": [128256, 8192],  # Full, not sharded
    
    # Layer 0 attention (TP-sharded)
    "model.layers.0.self_attn.q_proj.weight": [2048, 8192],  # 1/4 of [8192, 8192]
    "model.layers.0.self_attn.k_proj.weight": [256, 8192],   # 1/4 of [1024, 8192]
    "model.layers.0.self_attn.v_proj.weight": [256, 8192],   # 1/4 of [1024, 8192]
    "model.layers.0.self_attn.o_proj.weight": [8192, 2048],  # 1/4 of [8192, 8192]
    
    # Layer 0 MLP (TP-sharded)
    "model.layers.0.mlp.gate_proj.weight": [7168, 8192],     # 1/4 of [28672, 8192]
    "model.layers.0.mlp.up_proj.weight": [7168, 8192],       # 1/4
    "model.layers.0.mlp.down_proj.weight": [8192, 7168],     # 1/4
    
    # Layer 0 norms (replicated)
    "model.layers.0.input_layernorm.weight": [8192],
    "model.layers.0.post_attention_layernorm.weight": [8192],
    
    # ... layers 1-19 same pattern ...
}
# Total size: ~8.75GB (vs 140GB full model)
```

### Manifest File

Each sharded configuration includes a manifest describing the sharding:

```json
{
  "model_id": "meta-llama/Llama-3-70B",
  "created_at": "2024-12-01T00:00:00Z",
  "config": {
    "tensor_parallel": 4,
    "pipeline_parallel": 4
  },
  "shards": [
    {
      "file": "pp0_tp0.safetensors",
      "pp_rank": 0,
      "tp_rank": 0,
      "layers": ["model.embed_tokens", "model.layers.0:20"],
      "size_bytes": 9395240960,
      "checksum": "sha256:abc123..."
    },
    {
      "file": "pp0_tp1.safetensors",
      "pp_rank": 0,
      "tp_rank": 1,
      "layers": ["model.embed_tokens", "model.layers.0:20"],
      "size_bytes": 9395240960,
      "checksum": "sha256:def456..."
    }
    // ... 14 more shards
  ],
  "tp_sharding_spec": {
    "model.layers.*.self_attn.q_proj.weight": {"dim": 0},
    "model.layers.*.self_attn.k_proj.weight": {"dim": 0},
    "model.layers.*.self_attn.v_proj.weight": {"dim": 0},
    "model.layers.*.self_attn.o_proj.weight": {"dim": 1},
    "model.layers.*.mlp.gate_proj.weight": {"dim": 0},
    "model.layers.*.mlp.up_proj.weight": {"dim": 0},
    "model.layers.*.mlp.down_proj.weight": {"dim": 1}
  },
  "replicated_weights": [
    "model.embed_tokens.weight",
    "model.layers.*.input_layernorm.weight",
    "model.layers.*.post_attention_layernorm.weight",
    "model.norm.weight",
    "lm_head.weight"
  ]
}
```

### Bandwidth Comparison

| Approach | Download from Source | Network to Workers | Total |
|----------|---------------------|-------------------|-------|
| Naive (each worker downloads full files) | 140GB × 32 = 4.5TB | 0 | 4.5TB |
| Relay sharding (download once, shard, distribute) | 140GB | 140GB | 280GB |
| **Pre-sharded cache** | 0 (cached) | 140GB | **140GB** |
| Pre-sharded (cache miss) | 140GB (once) | 140GB | 280GB first time |

### Worker Weight Loading

```python
# On each worker:
class WorkerWeightLoader:
    def load_weights(self, assignment: WorkerAssignment) -> nn.Module:
        # 1. Determine my shard file
        shard_file = f"pp{assignment.pp_rank}_tp{assignment.tp_rank}.safetensors"
        shard_url = f"{assignment.weight_source.base_url}/{shard_file}"
        
        # 2. Download my shard only (8.75GB, not 140GB)
        local_path = self.download(shard_url)
        
        # 3. Build my model partition
        model_shard = self.build_model_structure(
            assignment.model_config,
            assignment.layers,
            assignment.tp_rank,
            assignment.tp_degree,
        )
        
        # 4. Load weights directly - they're already the right shape
        with safe_open(local_path, framework="pt") as f:
            state_dict = {k: f.get_tensor(k) for k in f.keys()}
        
        model_shard.load_state_dict(state_dict)
        
        # 5. Add LoRA if configured (random init, these are trained)
        if assignment.lora_config:
            self.add_lora_adapters(model_shard, assignment.lora_config)
        
        return model_shard
```

### Caching Strategy

**Popular models pre-sharded:**
- Llama 3 (8B, 70B, 405B)
- Mistral (7B)
- Mixtral (8x7B, 8x22B)
- Qwen (7B, 72B)
- Common configs: TP={2,4,8}, PP={2,4,8}

**On-demand sharding for:**
- Uncommon TP/PP combinations
- User-uploaded models
- New model releases

**Cache eviction:**
- LRU for uncommon configurations
- Popular configs pinned
- User-uploaded models: user-controlled retention

---

*End of Technical PRD v2.1*
