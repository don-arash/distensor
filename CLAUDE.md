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

# Sandbox with cloud API stack
make sandbox-cloud-up             # Start hub + workers + cloud API + Postgres/Redis/MinIO
make sandbox-cloud-down           # Tear down the entire stack and remove volumes
make sandbox-cloud-logs           # Tail logs from every sandbox-cloud container
make sandbox-cloud-scenario SCENARIO=...  # Run a scenario inside the runner container
make sandbox-cloud-migrate        # Run alembic upgrade head against the sandbox DB
make sandbox-cloud-seed           # Seed dev trainer + provider accounts and print API keys
make sandbox-console              # Run the console pointed at the sandbox cloud API
```

### Cloud Control Plane (Docker)
```bash
make cloud-up             # Start Postgres, Redis, MinIO, Prometheus
make cloud-down           # Stop cloud infrastructure
make cloud-logs           # View logs
make cloud-db-migrate MSG='description'  # Create new Alembic migration
make cloud-db-upgrade     # Apply pending migrations
make cloud-db-downgrade   # Rollback last migration
make cloud-api            # Run HTTP API server (dev mode, port 8000)
make cloud-hub            # Run gRPC Hub server (port 50051)
```

### Production Services (CLI)
```bash
# Start hub server
distensor-hub --port 50051 --host 0.0.0.0
# OR
python -m distensor.hub.server --port 50051 --no-auth

# Start node/worker
distensor-node --hub localhost:50051 --device cuda:0
# OR
python -m distensor.node.server --hub localhost:50051 --port 50052

# Start node as system daemon
distensor-node-daemon --hub localhost:50051
```

### Node App (Provider)
```bash
make install-node-app           # Editable install of server + TUI

# Server (supervisor)
distensor-server run      # Foreground run (used by LaunchAgent)
distensor-server start    # Load LaunchAgent; return
distensor-server stop     # Unload LaunchAgent; return
distensor-server restart  # Stop then start
distensor-server status   # One-line status, exit code = state
distensor-server setup    # Interactive credential setup
distensor-server logs     # Print log path, optionally tail

# TUI (provider dashboard)
distensor                 # Launch the terminal dashboard

# macOS packaging
make package-macos        # Build .pkg installer
```

### Console (React Web UI)
```bash
make console-install      # One-time pnpm install for the ui/ workspace
make console-dev          # Vite dev server on http://localhost:5173 (proxies /api → :8000)
make console-build        # Production bundle to ui/apps/console/dist/
```

### Documentation (Sphinx)
```bash
make docs-build           # Build to docs/_build/html
make docs-serve           # Build and serve locally (port 8080)
make docs-ui              # Copy built docs into the console app under public/docs
```

### Versioning
```bash
make bump-patch           # Bump patch version (X.Y.Z → X.Y.Z+1)
make bump-minor           # Bump minor version (X.Y.Z → X.Y+1.0)
make bump-major           # Bump major version (X.Y.Z → X+1.0.0)
make bump-pre             # Bump pre-release (X.Y.Z → X.Y.Z+1a0)
make changelog            # Regenerate CHANGELOG.md from commit history
make hooks-install        # Install the commit-msg hook (conventional commit enforcement)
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
- In-memory registries for standalone mode; hybrid Redis+Postgres registries via `distensor.cloud` for production

#### 2. Node (Compute Layer) - `distensor.node`
Worker daemon running on compute devices:
- **ComputeService**: Control plane interface (load shards, execute commands, checkpointing)
- **P2PService**: Data plane for direct worker-to-worker tensor transfers
- **ModelShard**: Holds PyTorch module partition and local optimizer
- **TensorBuffer**: Thread-safe synchronization primitive for cross-service communication
- **Compute Backends** (`node.compute`): CUDA (multi-GPU, memory fraction control), MPS (Apple Silicon), CPU (MKL optimizations) — auto-detected capabilities and precision support

#### 3. Training Orchestration - `distensor.training`
- **Trainer**: High-level API (`fit()`, `train_step()`)
- **PipelineScheduler**: Executes pipeline schedules (GPipe, 1F1B) with TP-aware routing
- **ShardLoader**: Distributes model shards to workers with TP weight slicing
- **ExecutionPlan**: Immutable compile-time decisions about algorithms and topology (fail-fast validation)
- **Algorithm Registries** (`training.algorithms`): Pluggable strategies for optimizer sync (Classic DP, ZeRO 1/2/3), pipeline schedules (GPipe, 1F1B, Interleaved), and communication algorithms (Ring, Tree)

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
- **ShardingSpec**: Defines tensor sharding strategy (Shard/Replicate per parameter)
- **Meta Device Support**: Load large models without holding full weights in memory

#### 6. Communication - `distensor.comm`
- **Transport Abstraction**: gRPC (production), InProcess (testing), LocalSocket (local distributed)
- **ClientManager**: Unified entry point for all gRPC communication
- **Service Clients**: Strongly-typed wrappers (`MeshClient`, `JobClient`, `WorkerClient`, `P2PClient`)
- **P2P Networking**: Direct worker-to-worker with NAT traversal (STUN/TURN)

#### 7. Mesh Discovery - `distensor.mesh`
Query available compute resources before committing to training:
- **Functions**: `query_mesh()`, `check_availability()`, `profile_model()`, `analyze_config_feasibility()`, `estimate_cost()`, `plan_parallelism()`, `plan_and_allocate()`
- Client-side model profiling (static analysis without execution)
- 30s cache TTL for mesh info to reduce coordinator load

#### 8. Cloud Control Plane - `distensor.cloud`
Production infrastructure layer (FastAPI HTTP + persistent storage):
- **API** (`cloud.api`): FastAPI app with routers for auth, oauth, runs, workers, allocations, usage, admin, install. WebSocket support. Auth via API keys with role-based access (User, Provider, Admin). Google OAuth sign-in
- **Services** (`cloud.services`): AuthService, RunService, AllocationService, WorkerRegistryService, AccountingService, TelemetryService
- **Database** (`cloud.db`): SQLAlchemy ORM models (User, Provider, Worker, Run, Allocation, LedgerEvent, APIKey) with Alembic migrations. PostgreSQL backend
- **Registry** (`cloud.registry`): HybridNodeRegistry (Redis for O(1) hot path + Postgres for durable records), PostgresRunRegistry
- **Cache** (`cloud.cache`): Redis client for heartbeats, leases, pub/sub, indexed worker sets
- **Observability** (`cloud.observability`): Prometheus metrics, structured JSON logging, OpenTelemetry tracing
- **gRPC Interceptors** (`cloud.grpc`): AuthInterceptor, MeteringInterceptor
- **Data flow**: Workers → Hub (gRPC :50051) → Redis/Postgres ← Cloud API (HTTP :8000 reads)

#### 9. Node App (Provider Surface) - `distributions/`
Cross-platform product for compute providers, separate from the training library:
- **Server** (`distributions/server/distensor_server`): Supervisor that runs a `NodeDaemon` in-process, serves a read-only HTTP status endpoint on `127.0.0.1:50054`, manages credentials via `keyring`, captures logs. Entry point: `distensor-server`
- **TUI** (`distributions/tui/distensor_tui`): Textual terminal dashboard with Dashboard, Health, Logs, Settings screens plus a first-run onboarding modal. Entry point: `distensor`. Does **not** depend on `distensor` — all state comes from the status endpoint
- **macOS** (`distributions/macos/`): LaunchAgent plist, curl-pipe installer template, uninstall script, `.pkg` builder (paused)
- **Status Endpoint Contract**: `/status`, `/metrics`, `/health`, `/logs`, `/config` (frozen, additive-only). `POST /cloud/proxy` reserved as stub
- **Install Router** (`distensor.cloud.api.routers.install`): Serves rendered bash installer and PEP 503 package index from the cloud API

#### 10. Console (Web UI) - `ui/`
React SPA for trainers, providers, and admins:
- **App** (`ui/apps/console/`): Vite + React application with routes, components, and API integration
- **API Client** (`ui/packages/api-client/`): Shared TypeScript client for the cloud HTTP API
- **Dev**: `make console-dev` runs Vite on `:5173` with `/api` proxied to the cloud API on `:8000`
- **Build**: `make console-build` produces a production bundle in `ui/apps/console/dist/`
- **Monorepo**: pnpm workspace managing apps and shared packages

#### 11. Distributed Optimizer - `distensor.optim`
- **DistributedOptimizer**: Wrapper around PyTorch optimizers for distributed training
- **ZeRO-3** (`optim.zero3`): Full parameter sharding — AllGather before forward/backward, ReduceScatter gradients, optimizer steps on local shard only
- **GradientSynchronizer**: DP gradient sync with bucketing and compression
- **Gradient Clipping**: `clip_grad_norm()`, `clip_grad_value()`, grad health checks
- **LR Schedulers** (`optim.schedulers`): Cosine annealing, linear warmup, OneCycle, warmup+cosine, StepLR — all with distributed state dict support
- **State Dict**: Checkpoint/restore for distributed optimizer state

### Execution Modes

- **`local`**: Single process, in-memory (dev/testing)
- **`local_distributed`**: Multi-process, local sockets (integration tests)
- **`local_workers`**: Multiple workers, in-process simulation
- **`sandbox`**: Docker environment (end-to-end testing)
- **`cloud`**: Full cloud infrastructure (renamed from `production` in April 2025)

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
├── cloud/         # Production cloud control plane (FastAPI, DB, Redis)
│   ├── api/       # HTTP endpoints and WebSocket handlers
│   ├── db/        # SQLAlchemy models and Alembic migrations
│   ├── services/  # Business logic (auth, runs, allocations, accounting, telemetry)
│   ├── registry/  # Hybrid Redis+Postgres node/run registries
│   ├── cache/     # Redis client wrapper
│   ├── grpc/      # Auth and metering interceptors
│   └── observability/  # Logging, metrics, tracing
├── comm/          # Communication layer (gRPC, P2P, transport abstraction)
├── core/          # Foundation (config, session, modes, exceptions)
├── data/          # Data pipeline (loaders, sources, streaming, prefetching)
├── graph/         # Model analysis (FX tracing, partitioning, visualization)
├── hub/           # Orchestration hub (registries, gRPC services)
├── mesh/          # Resource discovery (profiling, feasibility, cost estimation)
├── nn/            # Neural network interface (DistributedModel, sharding specs)
├── node/          # Compute nodes (workers, services, shards)
│   └── compute/   # Backends: CUDA, MPS, CPU
├── optim/         # Distributed optimizer (ZeRO-3, gradient sync, LR schedulers)
├── primitives/    # Low-level collectives (AllReduce, AllGather, ReduceScatter, etc.)
├── profiling/     # Performance profiling and analysis
├── proto/         # Protocol Buffers (gRPC service definitions)
├── results/       # Training results and attribution
├── sync/          # Synchronization (TP/PP/DP coordination)
├── training/      # Training orchestration (Trainer, PipelineScheduler)
│   └── algorithms/  # Pluggable optimizer, pipeline, and comm strategies
├── utils/         # Utilities (visualization)
└── weights/       # Weight distribution (large model support)

distributions/                      # Provider node app (separate packages)
├── server/                         # distensor-server supervisor
│   ├── pyproject.toml
│   └── distensor_server/           # Supervisor, status endpoint, credentials, log capture
├── tui/                            # distensor TUI dashboard
│   ├── pyproject.toml
│   └── distensor_tui/              # Textual app, screens, status client
└── macos/                          # macOS distribution (LaunchAgent, installer, .pkg)

ui/                                 # React web console (monorepo)
├── apps/console/                   # Main console SPA (Vite + React)
└── packages/api-client/            # Shared API client library

tests/             # Mirror structure of distensor/
sandbox/           # Docker-based testing environment (scenarios, harness)
docker/            # Dockerfiles (API, Hub, Console) and Prometheus config
docs/              # Sphinx documentation (architecture, modules, runbooks)
scripts/           # Utilities (proto generation, dev seeding)
plan/              # Development roadmap and implementation plans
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

### Architecture Documentation
- **C4 zoom hierarchy**: `architecture/system-design/context.rst` is the outermost view (actors + external systems); `overview.rst` zooms in to containers (Hub, Cloud, Mesh); each subsystem page (control-plane, data-plane, training-stack, worker-nodes, supporting-systems) is the component zoom. Each page picks **one** zoom level — don't try to explain the whole system on any single page.
- **One source of truth per fact**: ports, service names, proto methods, wire formats live on one page. Everywhere else links to it. Restating facts across pages is the #1 cause of doc drift.
- **ADRs for load-bearing decisions**: any choice that would surprise a new contributor or be expensive to reverse gets an ADR in `docs/architecture/decisions/`. Copy `template.md`, number sequentially, keep under two pages. ADRs are immutable once accepted — supersede with a new one, don't edit.
- **ADR triggers**: alters a load-bearing invariant (driver-mediated execution, explicit sharding, hub/cloud split, immutable ExecutionPlan, hybrid registry), changes a wire protocol or stored schema, shifts responsibility between Hub/Cloud/Worker/Trainer, or breaks public API.
- **Update diagrams in the same PR** as the code they describe. The PR template's "Architecture impact" section enforces this.
- **No aspirational APIs**: every code snippet, signature, and field name in docs must match real source. Document what exists; don't document TODOs.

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
- **HTTP API**: FastAPI + Uvicorn (cloud control plane)
- **Database**: PostgreSQL (SQLAlchemy ORM, Alembic migrations, asyncpg)
- **Cache/Pub-Sub**: Redis
- **Observability**: Prometheus, OpenTelemetry
- **Testing**: absl-py, pytest
- **Linting/Formatting**: Ruff (line length 100)
- **Web Console**: React, Vite, TypeScript (pnpm monorepo under `ui/`)
- **Provider TUI**: Textual (Python terminal UI framework)
- **Package Manager**: uv (with uv.lock) for Python, pnpm for JS
- **Build System**: Hatchling
- **Container Orchestration**: Docker Compose (sandbox + cloud infra)
- **Documentation**: Sphinx + MyST parser
- **Tensor Operations**: PyTorch, NumPy, safetensors

## Common Development Patterns

### Working with Parallel Configurations

Users specify parallelism via `ParallelConfig`:

```python
from distensor.core import ParallelConfig

config = ParallelConfig(
    data_parallel=4,    # Number of DP replicas
    tensor_parallel=2,  # Number of TP shards
    pipeline_parallel=2 # Number of PP stages
)
```

### Defining Model Sharding

Users provide explicit sharding specifications:

```python
from distensor.nn import ShardingSpec, Shard, Replicate, StageMapping

# Pipeline stages (regex patterns match module names)
stage_mapping = StageMapping([
    ["model.embed"],           # Stage 0
    ["model.layers.[0-5]"],   # Stage 1
    ["model.layers.[6-11]"],  # Stage 2
    ["model.norm", "lm_head"] # Stage 3
])

# Tensor parallelism (which dimensions to shard)
tp_spec = ShardingSpec({
    "model.layers.*.self_attn.q_proj.weight": Shard(dim=0),
    "model.layers.*.self_attn.o_proj.weight": Shard(dim=1),
    "model.layers.*.mlp.gate_proj.weight": Shard(dim=0),
    "model.layers.*.mlp.down_proj.weight": Shard(dim=1),
    "model.layers.*.input_layernorm.weight": Replicate(),
})
```

### Initialization and Session Management

```python
import distensor as ds

# Initialize session with execution mode
ds.init(mode="cloud", api_key="dt_u_...")

# Training code here

# Reset session
ds.reset()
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

### Role-Specific Installation

The project supports targeted installs via extras:
- `make install-trainer` — Minimal trainer SDK (no extra deps)
- `make install-worker` — Worker daemon (adds psutil for telemetry)
- `make install-worker-cuda` — NVIDIA GPU worker (adds psutil + CUDA torch)
- `make install-worker-mlx` — Apple Silicon worker (adds psutil + MLX, arm64 darwin only)
- `make install-cloud` — Cloud/hub (adds FastAPI, SQLAlchemy, Redis, Prometheus, OTel)
- `make install-dev` — Development (adds ruff, pytest, sphinx, mypy)
- `make install-sandbox` — Sandbox (adds docker)
- `make install-node-app` — Provider node app (distensor-server + distensor-tui)

## Production Considerations

1. **Hub State**: In-memory registries for standalone; HybridNodeRegistry (Redis+Postgres) via `distensor.cloud` for production persistence
2. **Dual Plane Architecture**: Hub (gRPC :50051) is the source of truth for orchestration; Cloud API (HTTP :8000) serves dashboards, SDK, and billing — non-critical path
3. **TP Latency**: Critical path, requires NVLink/InfiniBand for optimal performance
4. **Pipeline Bubble**: 1F1B reduces but doesn't eliminate overhead
5. **Memory Management**: Activations stored during pipeline execution; ZeRO-3 available for parameter sharding
6. **Checkpointing**: Regular intervals for recovery, distributed state dict support
7. **Auth**: API key-based with role scopes (User, Provider, Admin); gRPC interceptors for metering
