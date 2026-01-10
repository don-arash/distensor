# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**disTensor** is a decentralized distributed training platform enabling large-scale ML training using heterogeneous consumer compute. It provides explicit control over 4D parallelism (Data Parallel, Tensor Parallel, Pipeline Parallel, Sequence Parallel) while maintaining familiar PyTorch semantics.

## Common Commands

### Development Setup
```bash
# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install development dependencies
uv pip install -e ".[dev]"

# Full development setup (sync deps + generate protos)
make dev
```

### Code Quality & Building
```bash
make lint                  # Run ruff linting
make format               # Format code with ruff
make proto                # Generate protocol buffers from .proto files
make clean                # Remove generated proto files and caches
```

### Testing
```bash
make test                 # Run all tests (absltest via pytest)

# Run individual test files
python tests/core/test_config.py
python tests/training/test_trainer.py

# Run unittest discovery
uv run python -m unittest discover -t . -s tests -p 'test_*.py' -v
```

### Sandbox Environment (Docker)
```bash
make sandbox-up           # Start coordinator + 8 workers + runner
make sandbox-logs         # View logs
make sandbox-down         # Cleanup

# Run test scenarios
make sandbox-scenario SCENARIO=dp_only       # Data Parallel (2 workers)
make sandbox-scenario SCENARIO=tp_only       # Tensor Parallel (2 workers)
make sandbox-scenario SCENARIO=dp_tp_pp      # Full 3D (8 workers)
make sandbox-scenario SCENARIO=user_loop_dp  # User API demo with DP
make sandbox-scenario SCENARIO=user_loop_3d  # User API demo with 3D
```

### Production Services
```bash
# Start hub server
distensor-hub --port 50051 --host 0.0.0.0
# OR
python -m distensor.hub.server --port 50051 --no-auth

# Start node/worker
distensor-node --hub localhost:50051 --device cuda:0
# OR
python -m distensor.node.server --hub localhost:50051 --port 50052
```

## High-Level Architecture

### Core Architectural Pattern: Driver-Mediated Execution

disTensor uses a **driver-mediated architecture** where the user process orchestrates training:
- User's process handles data loading and scheduling
- Hub coordinates topology but isn't on critical path for training
- Workers execute computation and sync directly via P2P
- Control plane (gRPC) for orchestration, data plane (P2P) for tensor transfers

### Main Components

#### 1. Hub (Control Plane) - `distensor.hub`
Central orchestration server managing distributed training:
- **Registries**: `NodeRegistry` (tracks compute nodes), `JobRegistry` (manages jobs), `TopologyRegistry` (assigns 4D parallelism positions)
- **gRPC Services**: `MeshService`, `JobService`, `TrainingService`, `CheckpointService`, `SyncService`
- Currently in-memory (ephemeral state), designed for Redis/etcd persistence in production
- Single point of failure, needs HA setup for production

#### 2. Node (Compute Layer) - `distensor.node`
Worker daemon running on compute devices:
- **ComputeService**: Control plane interface (load shards, execute commands, checkpointing)
- **P2PService**: Data plane for direct worker-to-worker tensor transfers
- **ModelShard**: Holds PyTorch module partition and local optimizer
- **TensorBuffer**: Thread-safe synchronization primitive for cross-service communication

#### 3. Training Orchestration - `distensor.training`
- **Trainer**: High-level API (`fit()`, `train_step()`)
- **PipelineScheduler**: Executes pipeline schedules (GPipe, 1F1B) with TP-aware routing
- **ShardLoader**: Distributes model shards to workers with TP weight slicing
- **ExecutionPlan**: Immutable compile-time decisions about algorithms and topology (fail-fast validation)

#### 4. Synchronization - `distensor.sync`
Coordinates 4D parallel communication patterns:
- **TPSyncExecutor**: Tensor Parallel AllReduce (ring algorithm, <1ms critical path)
- **PPTransferExecutor**: Pipeline Parallel point-to-point transfers (1-10ms, pipeline bubble)
- **DPSyncExecutor**: Data Parallel gradient sync (ring AllReduce at step end, 10-100ms)
- **WorkerTopology**: 3D grid organization `(dp_rank, tp_rank, pp_stage)`
- Supports simulation mode (in-process testing) and distributed mode (P2P networking)

#### 5. Neural Network Interface - `distensor.nn`
- **DistributedModel**: Wrapper around `torch.nn.Module` with sharding configuration
- **StageMapping**: Defines pipeline stage boundaries using string patterns
- **TensorParallelSpec**: Defines tensor sharding strategy (row/column/replicate)
- **Meta Device Support**: Load large models without holding full weights in memory

#### 6. Communication - `distensor.comm`
- **Transport Abstraction**: gRPC (production), InProcess (testing), LocalSocket (local distributed)
- **ClientManager**: Unified entry point for all gRPC communication
- **Service Clients**: Strongly-typed wrappers (`MeshClient`, `JobClient`, `WorkerClient`, `P2PClient`)
- **P2P Networking**: Direct worker-to-worker with NAT traversal (STUN/TURN)

#### 7. Mesh Discovery - `distensor.mesh`
Query available compute resources before committing to training:
- **Functions**: `query_mesh()`, `check_availability()`, `profile_model()`, `analyze_config_feasibility()`, `estimate_cost()`
- Client-side model profiling (static analysis without execution)
- 30s cache TTL for mesh info to reduce coordinator load

### Execution Modes

- **`local`**: Single process, in-memory (dev/testing)
- **`local_distributed`**: Multi-process, local sockets (integration tests)
- **`local_workers`**: Multiple workers, in-process simulation
- **`sandbox`**: Docker environment (end-to-end testing)
- **`production`**: Full cloud infrastructure

### Communication Patterns

**Control Plane (gRPC):** Topology assignment, model shard loading, pipeline commands, checkpoint operations

**Data Plane (P2P):** TP AllReduce, PP transfers, DP gradient sync, checkpoint streaming

Workers sync directly for low-latency tensor transfers, bypassing hub on critical path.

### Key Design Philosophy

- **Technical User Assumption**: Users understand distributed training concepts
- **Explicit User Control**: Users define `StageMapping` and `TensorParallelSpec` (no "magic" auto-sharding)
- **User Owns Training Loop**: System handles distribution, user controls high-level flow
- **User-Side Data Pipeline**: Data loading runs on user's process, not workers
- **Immutable Execution Plans**: Compiled once, executed repeatedly (predictable, debuggable)
- **Mesh-Aware Configuration**: Query resources before committing to training
- **Loss Attribution**: Results traceable to workers/stages/data

## Directory Structure

```
distensor/
├── auth/          # Authentication (API keys, gRPC interceptors)
├── checkpoint/    # Distributed checkpointing with sharding support
├── comm/          # Communication layer (gRPC, P2P, transport abstraction)
├── core/          # Foundation (config, session, modes, exceptions)
├── data/          # Data pipeline (loaders, sources, streaming)
├── graph/         # Model analysis (FX tracing, partitioning)
├── hub/           # Orchestration hub (registries, gRPC services)
├── mesh/          # Resource discovery (profiling, feasibility, cost estimation)
├── nn/            # Neural network interface (DistributedModel, sharding specs)
├── node/          # Compute nodes (workers, services, shards)
├── optim/         # Distributed optimizer (gradient sync, bucketing)
├── primitives/    # Low-level collectives (AllReduce, AllGather, etc.)
├── profiling/     # Performance profiling
├── proto/         # Protocol Buffers (gRPC service definitions)
├── results/       # Training results and attribution
├── sync/          # Synchronization (TP/PP/DP coordination)
├── training/      # Training orchestration (Trainer, PipelineScheduler)
├── utils/         # Utilities
└── weights/       # Weight distribution (large model support)

tests/             # Mirror structure of distensor/
sandbox/           # Docker-based testing environment
plan/              # Development roadmap and implementation plans
prod_plan/         # Production deployment architecture
```

## Code Style Guidelines

### Implementation Guardrails
- **ALL CODE MUST BE PRODUCTION-READY**: No simulations, placeholders, or assumptions
- Write robust, realistic, thoroughly validated code
- Minimal code, avoid unnecessary indirection
- Functions/classes must be terse
- Avoid code bloat, eliminate dead code
- Single-level try-except blocks

### Exception Handling
- Define custom exceptions in `distensor.core.exceptions`
- All exceptions inherit from `DisTensorError`
- Use specific exception types (e.g., `ConfigurationError`, `ConnectionError`, `TopologyError`)

### Documentation
- All public modules/classes/functions need docstrings
- Google-style docstrings (Args, Returns, Raises)
- Concise: explain *what* and *why*, not *how*
- Private helpers need docstrings only if non-obvious

### Type Hints
- Complete type annotations for public functions
- Modern Python typing (`list`, `dict`, `X | None`)
- Use `TypeAlias` for complex types

### Testing
- Tests in `tests/` mirroring source structure
- Use `make test` for full suite
- Test names clearly describe behavior
- Test framework: absl-py (absltest)

### gRPC & Protocol Buffers
- Generated files excluded from linting
- Use converters in `distensor.comm.converters` to translate between proto and Python types
- Run `make proto` after `.proto` changes
- Key proto files: `auth.proto`, `checkpoint.proto`, `common.proto`, `config.proto`, `mesh.proto`, `services.proto`, `sync.proto`, `training.proto`, `worker.proto`

## Technology Stack

- **Language**: Python 3.10+
- **ML Framework**: PyTorch 2.0+
- **RPC**: gRPC + Protocol Buffers
- **Testing**: absl-py, pytest
- **Linting/Formatting**: Ruff (line length 100)
- **Package Manager**: uv (with uv.lock)
- **Build System**: Hatchling
- **Container Orchestration**: Docker Compose (sandbox)
- **Tensor Operations**: PyTorch, NumPy, safetensors

## Common Development Patterns

### Working with Parallel Configurations

Users specify parallelism via `ParallelConfig`:

```python
from distensor.core import ParallelConfig

config = ParallelConfig(
    data_parallel_degree=4,    # Number of DP replicas
    tensor_parallel_degree=2,  # Number of TP shards
    pipeline_parallel_degree=2 # Number of PP stages
)
```

### Defining Model Sharding

Users provide explicit sharding specifications:

```python
from distensor.nn import StageMapping, TensorParallelSpec

# Pipeline stages (regex patterns match module names)
stage_mapping = StageMapping([
    ["model.embed"],           # Stage 0
    ["model.layers.[0-5]"],   # Stage 1
    ["model.layers.[6-11]"],  # Stage 2
    ["model.norm", "lm_head"] # Stage 3
])

# Tensor parallelism (which dimensions to shard)
tp_spec = TensorParallelSpec([
    ("model.layers.*.self_attn.q_proj", "column"),
    ("model.layers.*.self_attn.o_proj", "row"),
    ("model.layers.*.mlp.gate_proj", "column"),
    ("model.layers.*.mlp.down_proj", "row"),
])
```

### Initialization and Session Management

```python
import distensor as dt

# Initialize session with execution mode
dt.init(mode="production", hub_url="hub.distensor.dev:50051")

# Training code here

# Reset session
dt.reset()
```

### Working with Execution Plans

`ExecutionPlan` is immutable and compiled once:
- Fail-fast validation at startup
- Contains topology, schedule, synchronization strategy
- Used repeatedly during training for predictable execution

### Communication Flows

When modifying communication code, understand the distinction:
- **Control Plane (gRPC)**: Use `ClientManager` and typed service clients
- **Data Plane (P2P)**: Direct tensor transfers via `P2PClient`
- Workers bypass hub for low-latency synchronization

### Adding New gRPC Services

1. Define service in `.proto` files
2. Run `make proto` to generate Python code
3. Implement service in `distensor.hub` (server) or `distensor.node` (worker)
4. Add client wrapper in `distensor.comm.clients`
5. Use converters in `distensor.comm.converters` for type translation

## Production Considerations

1. **Hub State**: Currently in-memory (ephemeral), needs Redis/etcd for persistence
2. **Single Point of Failure**: Hub is singleton, needs HA setup
3. **TP Latency**: Critical path, requires NVLink/InfiniBand for optimal performance
4. **Pipeline Bubble**: 1F1B reduces but doesn't eliminate overhead
5. **Memory Management**: Activations stored during pipeline execution
6. **Checkpointing**: Regular intervals for recovery
