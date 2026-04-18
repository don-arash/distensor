# disTensor Sandbox

Docker-based distributed training sandbox using production `distensor` modules.

## Quick Start

### Standalone Mode (no external dependencies)

```bash
# Start all containers
make sandbox-up

# Run internal scenarios (use SandboxOrchestrator)
make sandbox-scenario SCENARIO=dp_only           # Data Parallel (2 workers)
make sandbox-scenario SCENARIO=tp_only           # Tensor Parallel (2 workers)
make sandbox-scenario SCENARIO=dp_tp_pp          # Full 3D Parallel (8 workers)
make sandbox-scenario SCENARIO=grad_correctness  # Distributed step vs torch reference (2 workers)

# Run user integration scenarios (show user-facing API patterns)
make sandbox-scenario SCENARIO=user_loop_dp   # User loop with DP (2 workers)
make sandbox-scenario SCENARIO=user_loop_tp   # User loop with TP (2 workers)
make sandbox-scenario SCENARIO=user_loop_3d   # User loop with 3D (8 workers)

# View logs
make sandbox-logs

# Cleanup
make sandbox-down
```

### Cloud Mode (with full control plane)

Cloud mode runs the sandbox with the full cloud control plane including:
- **PostgreSQL**: Durable storage (provider ownership, worker capabilities, runs, billing)
- **Redis**: Ephemeral worker state (heartbeats, status, endpoints) for O(1) lookups
- **MinIO**: S3-compatible checkpoint/log storage
- **Cloud Hub**: Production gRPC control plane with `HybridNodeRegistry`
- **Cloud API**: HTTP API for dashboards (read-only worker state)

#### Hybrid Registry Architecture

In cloud mode, the Hub uses `HybridNodeRegistry` which combines Redis and Postgres:

```
Workers ──► Hub (gRPC :50051)
             │
             ├─► RegisterNode
             │    ├─► Redis: worker:{id} (hash) - fast lookups
             │    └─► Postgres: Worker row - durable record
             │
             └─► HeartbeatNode (HOT PATH)
                  └─► Redis only: O(1) update, no DB hit

Cloud API (HTTP :8000) ◄─── Dashboard/SDK
             │
             └─► GET /workers
                  ├─► Redis: live status, endpoints
                  └─► Postgres: provider info, capabilities
```

This separation ensures:
- **Scalability**: Redis handles millions of worker heartbeats at O(1)
- **Durability**: Postgres stores billing and audit data
- **Single source of truth**: Hub writes, Cloud API reads

```bash
# Start sandbox with cloud infrastructure
make sandbox-cloud-up

# Run database migrations (first time only)
make sandbox-cloud-migrate

# Run scenarios against cloud hub
make sandbox-cloud-scenario SCENARIO=dp_only

# View logs
make sandbox-cloud-logs

# Cleanup
make sandbox-cloud-down
```

#### Cloud Mode Endpoints

| Service | Port | Description |
|---------|------|-------------|
| Hub (gRPC) | 50051 | Cloud control plane |
| API (HTTP) | 8000 | Dashboard API, WebSocket |
| Postgres | 5432 | Database |
| Redis | 6379 | Cache, pub/sub |
| MinIO | 9000 | Object storage |
| MinIO Console | 9001 | MinIO web UI |

#### Training Job E2E (Cloud Mode)

This section shows the full "well-lit" path to:
- obtain an API key, install the package, and integrate with your code
- monitor runs and manage leases end-to-end
- verify distributed topology (which shard is on which lease)

##### Step 1: Start cloud sandbox

```bash
make sandbox-cloud-up
make sandbox-cloud-migrate
```

##### Step 2: Configure endpoints and API key

```bash
export DISTENSOR_HUB_ENDPOINT=localhost:50051
export DISTENSOR_API_ENDPOINT=http://localhost:8000
export DISTENSOR_API_KEY=dst_your_api_key
```

##### Step 3: Install the package

```bash
# From this repo (recommended for sandbox)
uv pip install -e .
```

##### Step 4: Create a run (Cloud API)

```bash
curl -sS "$DISTENSOR_API_ENDPOINT/runs" \
  -H "X-API-Key: $DISTENSOR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "total_steps": 1000,
    "parallel_config": {
      "data_parallel": 2,
      "tensor_parallel": 2,
      "pipeline_parallel": 2
    },
    "metadata": {
      "project": "sandbox-3d-demo"
    }
  }'
```

##### Step 5: Request worker leases (Cloud API)

```bash
curl -sS "$DISTENSOR_API_ENDPOINT/allocations" \
  -H "X-API-Key: $DISTENSOR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "RUN_ID_FROM_CREATE",
    "worker_count": 8,
    "compute_backends": ["cuda"],
    "min_gpu_memory_gb": 40,
    "lease_duration_seconds": 3600
  }'
```

The response includes `node_id`, `endpoint`, and per-shard ranks (`dp_rank`, `tp_rank`, `pp_rank`)
plus `lease_expires_at`. Use this to bind shards to leases.

##### Step 6: Integrate with your training code

```python
import json
import os
import urllib.request

import distensor as ds
import torch

from distensor.hub import NodePosition, TopologyAssignment
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.training import Trainer
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec

# 1) Initialize session
ds.init(mode="sandbox", api_key=os.environ["DISTENSOR_API_KEY"])

# 2) Build model and parallel config
model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=4)
config = ds.ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
stage_mapping = build_stage_mapping(model, pp_degree=config.pipeline_parallel)
tp_spec = build_tp_spec(model, tp_degree=config.tensor_parallel)

# 3) Fetch allocations from Cloud API and build topology
run_id = os.environ["DISTENSOR_RUN_ID"]
api_endpoint = os.environ["DISTENSOR_API_ENDPOINT"]
api_key = os.environ["DISTENSOR_API_KEY"]

request = urllib.request.Request(
    f"{api_endpoint}/allocations/run/{run_id}",
    headers={"X-API-Key": api_key},
)
with urllib.request.urlopen(request) as response:
    payload = json.loads(response.read().decode("utf-8"))
allocation_items = payload["items"]

topology = TopologyAssignment(
    job_id=run_id,
    dp_degree=config.data_parallel,
    tp_degree=config.tensor_parallel,
    pp_degree=config.pipeline_parallel,
    positions=[
        NodePosition(
            node_id=a["node_id"],
            dp_rank=a["dp_rank"],
            tp_rank=a["tp_rank"],
            pp_stage=a["pp_rank"],
        )
        for a in allocation_items
    ],
)
node_endpoints = {
    a["node_id"]: {"compute": a["endpoint"], "p2p": a["p2p_endpoint"]}
    for a in allocation_items
}

# 4) Wrap model + optimizer and start training
dist_model = DistributedModel(
    model=model,
    parallel_config=config,
    stage_mapping=stage_mapping,
    tensor_parallel_spec=tp_spec,
)
dist_optimizer = DistributedOptimizer(
    base_optimizer=torch.optim.AdamW(dist_model.parameters(), lr=1e-4),
    model=dist_model,
)

trainer = Trainer(
    model=dist_model,
    optimizer=dist_optimizer,
    topology=topology,
    node_endpoints=node_endpoints,
    job_id=run_id,
)
trainer.run(my_loader, epochs=1)
```

##### Monitor runs and leases (Cloud API)

- Run status and progress:
  - `GET /runs/{run_id}`
  - `PATCH /runs/{run_id}/progress`
  - `PATCH /runs/{run_id}/status`
- Latest metrics and artifacts:
  - `GET /runs/{run_id}/metrics`
  - `GET /runs/{run_id}/artifacts`
- Allocation leases:
  - `GET /allocations/run/{run_id}`
  - `POST /allocations/{allocation_id}/extend`
  - `POST /allocations/{allocation_id}/release`
- Usage accounting:
  - `POST /usage/events`
  - `GET /usage/run/{run_id}`
  - `GET /usage/run/{run_id}/events`

##### Verify topology and shard placement

Use allocations to see shard-to-lease mapping:

```bash
curl -sS "$DISTENSOR_API_ENDPOINT/allocations/run/$RUN_ID" \
  -H "X-API-Key: $DISTENSOR_API_KEY"
```

For runtime topology, query the hub SyncService:

```python
from distensor.comm import ClientConfig, ClientManager
from distensor.proto import GetTopologyRequest, JobId

manager = ClientManager(ClientConfig(endpoint=os.environ["DISTENSOR_HUB_ENDPOINT"], insecure=True))
resp = manager.sync.get_topology(GetTopologyRequest(job_id=JobId(uuid=run_id)))
for w in resp.workers:
    print(w.worker_id, w.dp_rank, w.tp_rank, w.pp_stage)
manager.close()
```

#### Configuration

Copy `sandbox/env.example` to `sandbox/.env` and customize:

```bash
# For local dev (default)
DISTENSOR_ENV=dev

# For staging (connect to remote staging)
DISTENSOR_ENV=staging
DISTENSOR_API_ENDPOINT=https://api.staging.distensor.io
DISTENSOR_HUB_ENDPOINT=hub.staging.distensor.io:50051
DISTENSOR_API_KEY=dst_your_api_key
```

## Architecture

### Standalone Mode (In-Memory)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Docker Network                                  │
│                                                                              │
│  ┌───────────────────┐      ┌────────────────────────────────────────────┐  │
│  │    Coordinator    │◄────►│                 Workers                    │  │
│  │    (Hub Server)   │      │                                            │  │
│  │                   │      │  ┌────────┐  ┌────────┐       ┌────────┐  │  │
│  │  • MeshService    │      │  │worker_0│  │worker_1│  ...  │worker_7│  │  │
│  │  • SyncService    │      │  │ dp=0   │  │ dp=0   │       │ dp=1   │  │  │
│  │  • TrainService   │      │  │ tp=0   │  │ tp=1   │       │ tp=1   │  │  │
│  │  • NodeRegistry   │      │  │ pp=0   │  │ pp=0   │       │ pp=1   │  │  │
│  │    (in-memory)    │      │  └───┬────┘  └───┬────┘       └───┬────┘  │  │
│  └─────────┬─────────┘      │      └───────────┴── P2P Mesh ───┴────────┤  │
│            │                └────────────────────────────────────────────┘  │
│  ┌─────────┴─────────┐                                                      │
│  │      Runner       │   Executes scenarios using production Trainer        │
│  │                   │   and DistributedModel, DistributedOptimizer         │
│  │  • Orchestrator   │                                                      │
│  │  • Scenarios      │                                                      │
│  └───────────────────┘                                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Cloud Mode (Redis + Postgres)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Docker Network                                  │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                        Cloud Infrastructure                          │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐             │    │
│  │  │ Postgres │  │  Redis   │  │  MinIO   │  │Cloud API │             │    │
│  │  │ (durable │  │(ephemeral│  │  (S3)    │  │ (HTTP)   │             │    │
│  │  │ workers) │  │ workers) │  │          │  │          │             │    │
│  │  └────┬─────┘  └────┬─────┘  └──────────┘  └──────────┘             │    │
│  │       │             │                                                │    │
│  │       └──────┬──────┘                                                │    │
│  │              ▼                                                       │    │
│  │  ┌────────────────────┐                                              │    │
│  │  │    Hub (gRPC)      │◄──── HybridNodeRegistry                      │    │
│  │  │  • MeshService     │      (Redis for heartbeats,                  │    │
│  │  │  • SyncService     │       Postgres for durable state)            │    │
│  │  │  • TrainService    │                                              │    │
│  │  └─────────┬──────────┘                                              │    │
│  └────────────┼─────────────────────────────────────────────────────────┘    │
│               │                                                              │
│               ▼                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐     │
│  │                         Workers                                     │     │
│  │  ┌────────┐  ┌────────┐       ┌────────┐                           │     │
│  │  │worker_0│  │worker_1│  ...  │worker_7│  ──► P2P Mesh             │     │
│  │  └────────┘  └────────┘       └────────┘                           │     │
│  └────────────────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Components

| Service | Port | Description |
|---------|------|-------------|
| `coordinator` | 50051 | Hub with Mesh/Sync/Training gRPC services |
| `runner` | - | Scenario execution (uses `SandboxOrchestrator`) |
| `worker_0..7` | 50060-50067 (gRPC), 50070-50077 (P2P) | Compute nodes |

## Scenarios

### Internal Scenarios (SandboxOrchestrator)

These scenarios use `SandboxOrchestrator` for internal testing:

#### DP-Only: Data Parallelism

2 workers, each holding a full model replica. Gradients are all-reduced across replicas.

```bash
make sandbox-scenario SCENARIO=dp_only
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)`

#### TP-Only: Tensor Parallelism

2 workers, each holding half the model weights (column/row sharding).

```bash
make sandbox-scenario SCENARIO=tp_only
```

**Config:** `ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1)`

#### DP+TP+PP: Full 3D Parallelism

8 workers in a 2×2×2 topology combining all three parallelism strategies.

```bash
make sandbox-scenario SCENARIO=dp_tp_pp
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)`

**Value-level assertions:** the scenario enforces several invariants
beyond "training ran to completion":

- **Loss varies across steps.** `len(set(round(loss, 8) for loss in losses)) > 1`
  rejects a stubbed forward/backward that reports the same value every
  step. Not monotone-decreasing (robust to legitimate noise), just
  "more than one distinct value".
- **Checkpoint SHA-256 matches disk bytes.** `SandboxOrchestrator.verify_checkpoint`
  recomputes SHA-256 on each shard file and fails the scenario on
  manifest-vs-disk mismatch.
- **Distinct `(dp_rank, tp_rank, stage_id)` triples.** All 8 shards
  in the manifest must occupy distinct topology coordinates — the
  post-ADR-0007 invariant that a regressed rank decomposition would
  break.

**SP not supported.** `sequence_parallel` is accepted in
`ParallelConfig` for forward-compat but any value > 1 raises
`ConfigurationError`; keep it at the default `1` until SP lands
end-to-end on the worker/sync/kernel side.

#### grad_correctness: Distributed step vs. torch reference

**Correctness scenario**, not a perf scenario. Runs **one** seeded training
step through the real distributed stack (Docker workers, gRPC, real
TP/PP/DP sync executors, real `Trainer`, real `DistributedOptimizer`)
and asserts the post-step parameters match what a single-process
`torch.optim` step would produce from the same seeded init on the same
batch.

The default `run()` entry point sweeps every `(optimizer, dtype)` cross
product:

- **Optimizers:** `sgd`, `adam`, `adamw` (all at `lr=1e-2`, no momentum/decay)
- **Dtypes:** `float32`, `bfloat16` (subprocess-probed at startup; bf16 is
  skipped with a warning if the local PyTorch wheel's bf16 `nn.Linear`
  kernel `SIGILL`s, which is common on Docker/ARM64 on Apple Silicon)

```bash
make sandbox-scenario SCENARIO=grad_correctness
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)`,
each sweep runs 1 step at batch size 8. Tolerances resolve per dtype
(`fp32: 1e-4`, `bf16: 5e-2`).

**What it validates** (that other scenarios don't):
- Collective math (ring AllReduce accumulation order, DP sync scaling,
  TP gather/reduce placement) at single-step precision across every
  supported optimizer.
- `Trainer.save_checkpoint()` actually performs distributed checkpointing
  — it routes through `DistributedCheckpointer.save_distributed`, each
  worker dumps its post-step shard via `SaveCheckpointShard`, and the
  manifest tags every shard with `(pp_stage, dp_rank, tp_rank)` from the
  topology. The `tp_rank` field lands on the `ShardLocation` proto so
  the worker self-reports its coordinate directly on the wire.
- `sandbox/state_gather.py::reconstruct_state_dict` correctly merges TP
  slices (concat on the declared shard dim), verifies DP replicas are
  bit-identical (a divergence here means DP AllReduce is broken), and
  unions PP stages by un-sanitizing FX-serde parameter names back to
  source names.
- `distensor.nn.module_registry` preserves parameter dtype end-to-end
  through `extract_layer_spec` → `reconstruct_layer`, so bf16/fp16 models
  actually round-trip at the intended precision instead of being
  silently upcast to fp32 on the worker side.

**Scope boundaries** (by design):
- One step only. Multi-step drift is numerics, not a correctness bug.
- Weights-only comparison — the scenario does not reconstruct distributed
  optimizer state across ZeRO shards. ZeRO-1/2/3 is a follow-up.
- Dtype sweeps auto-skip when the local PyTorch build can't execute
  `nn.Linear` at the target dtype. The fp32 sweeps always run.

**When it fails:**
The scenario prints the first ten divergent parameters with their
`max|Δ|` and raises `AssertionError`, so sandbox CI fails fast on the
specific weight that diverged. Check in order: (a) did `save_distributed`
tag the manifest correctly (look at `{checkpoint_dir}/gather_*/manifest.json`),
(b) is every worker's `model_worker_*.pt` present under the per-coord
subdir on the shared volume, (c) did the reference and distributed runs
get the same initial weights (seed drift would surface here).

---

### User Integration Scenarios

These scenarios demonstrate how end-users integrate disTensor into their training workflows.
They show **both API styles**: high-level (`ds.init()` + `Trainer.run()`) and explicit
(`train_step()` loop for fine control).

#### user_loop_dp: User Training Loop with Data Parallel

```bash
make sandbox-scenario SCENARIO=user_loop_dp
```

**Config:** `ParallelConfig(data_parallel=2)`

Demonstrates the simplest integration pattern:

```python
import distensor as ds
from distensor.training import Trainer

# 1. Initialize disTensor
ds.init(mode="sandbox", api_key="dst_test_...")

# 2. Wrap model and optimizer
dist_model = DistributedModel(my_model, config, stage_mapping)
dist_optimizer = DistributedOptimizer(my_optimizer, dist_model)

# 3. Create trainer
trainer = Trainer(model=dist_model, optimizer=dist_optimizer, hub_endpoint=...)

# 4. User's training loop
for batch in my_dataloader:
    result = trainer.train_step(batch["inputs"], batch["labels"])
    print(f"Step {result.step}: loss={result.loss:.4f}")
```

#### user_loop_tp: User Training Loop with Tensor Parallel

```bash
make sandbox-scenario SCENARIO=user_loop_tp
```

**Config:** `ParallelConfig(tensor_parallel=2)`

Shows tensor sharding with `ShardingSpec`:

```python
from sandbox.models import build_tp_spec

# Build TP spec - defines how weights are sharded
tp_spec = build_tp_spec(model, tp_degree=2)

dist_model = DistributedModel(
    model=model,
    parallel_config=config,
    stage_mapping=stage_mapping,
    tensor_parallel_spec=tp_spec,  # Enable tensor sharding
)
```

#### user_loop_3d: User Training Loop with Full 3D Parallelism

```bash
make sandbox-scenario SCENARIO=user_loop_3d
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)`

Shows the most complex configuration with 8 workers:
- Data Parallel: Gradient AllReduce across replicas
- Tensor Parallel: Weight sharding within each replica
- Pipeline Parallel: Model split into stages

```python
# Full 3D configuration
config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
stage_mapping = build_stage_mapping(model, pp_degree=2)
tp_spec = build_tp_spec(model, tp_degree=2)

dist_model = DistributedModel(
    model=model,
    parallel_config=config,
    stage_mapping=stage_mapping,
    tensor_parallel_spec=tp_spec,
)
```

## Production Modules Used

The sandbox directly uses these production `distensor` modules:

| Module | Purpose |
|--------|---------|
| `distensor.training.Trainer` | Training orchestration and scheduling |
| `distensor.nn.DistributedModel` | Model partitioning and distribution |
| `distensor.optim.DistributedOptimizer` | Gradient sync and optimizer state |
| `distensor.data.DataLoader` | Batch management and prefetching |
| `distensor.data.SyntheticSource` | Toy data generation |
| `distensor.checkpoint` | Distributed checkpoint save/load |
| `distensor.hub` | Coordinator server (MeshService, SyncService) |
| `distensor.node` | Worker daemon with compute backends |

## Local Optimizer Architecture

Each worker node has its own optimizer that applies parameter updates locally:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         TRAINING STEP FLOW                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. SHARD LOADING (once per job):                                            │
│     ┌──────────────┐  LoadShardRequest  ┌──────────────┐                     │
│     │   Trainer    │ ─────────────────► │   Worker     │                     │
│     │              │  optimizer_config: │              │                     │
│     │ AdamW(lr=1e-4)  • type: "adamw"   │ Creates local│                     │
│     │              │  • lr: 1e-4        │ AdamW optimizer                    │
│     │              │  • dp_rank/degree  │              │                     │
│     └──────────────┘                    └──────────────┘                     │
│                                                                              │
│  2. FORWARD/BACKWARD:                                                        │
│     Each worker computes gradients on its shard                              │
│                                                                              │
│  3. GRADIENT SYNC (DP only):                                                 │
│     SyncGradients → AllReduce across DP replicas                             │
│     Each worker scales gradients by 1/dp_degree                              │
│                                                                              │
│  4. OPTIMIZER STEP:                                                          │
│     ┌──────────────┐  OptimizerStepCmd  ┌──────────────┐                     │
│     │   Trainer    │ ─────────────────► │   Worker     │                     │
│     │              │  grad_clip: 1.0    │              │                     │
│     │              │  zero_grad: True   │ optimizer.step()                   │
│     └──────────────┘                    │ (local update) │                   │
│                                         └──────────────┘                     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Why Local Optimizers?

1. **Reduced Communication**: Only gradients are synchronized, not optimizer states
2. **Stateful Optimizers**: Adam/AdamW maintain per-parameter momentum buffers locally
3. **Consistent Updates**: After DP gradient sync, all replicas have identical gradients
4. **Checkpointing**: Each node saves its optimizer state for resumable training

## Orchestrator

The `SandboxOrchestrator` wires together production modules:

```python
from sandbox.orchestrator import SandboxOrchestrator
from distensor.core.config import ParallelConfig

orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
result = orch.run_training(config, epochs=2, checkpoint_every=1)

print(f"Trained {result.total_steps} steps, final loss: {result.final_loss}")
```

## Toy Models

The `sandbox.models` module provides test architectures:

```python
from sandbox.models import ToyTransformer, ToyMLP, build_stage_mapping, build_tp_spec

# Create a small transformer
model = ToyTransformer(vocab_size=128, hidden_size=64, num_layers=4)

# Auto-partition for pipeline parallelism
stage_mapping = build_stage_mapping(model, pp_degree=2)
# → Stage 0: embed, layers.0, layers.1
# → Stage 1: layers.2, layers.3, head

# Create tensor parallel spec
tp_spec = build_tp_spec(model, tp_degree=2)
```

## Checkpointing

Checkpoints are saved to a shared Docker volume (`sandbox_checkpoints`):

```
/checkpoints/
├── dp_only/
│   ├── manifest.json          # Checkpoint metadata
│   ├── model_shard_0.pt       # Model parameters
│   └── optimizer_shard_0.pt   # Optimizer state
├── tp_only/
│   ├── manifest.json
│   ├── model_shard_0.pt       # TP rank 0
│   └── model_shard_1.pt       # TP rank 1
└── dp_tp_pp/
    ├── manifest.json
    └── ... (4 shards for 2 PP stages × 2 TP ranks)
```

## Network Fault Injection

The `sandbox.network` module provides fault simulation:

```python
from sandbox.network import NetworkController

controller = NetworkController()

# Add latency to a container
controller.add_latency("distensor_worker_0", latency_ms=100, jitter_ms=10)

# Add packet loss
controller.add_packet_loss("distensor_worker_1", loss_percent=5)

# Simulate network partition
controller.partition(["distensor_worker_0", "distensor_worker_1"])

# Heal all network issues
controller.heal_all()
```

## MeshHarness for Host Testing

For running tests from the host machine:

```python
from sandbox.harness import MeshHarness, HarnessConfig

config = HarnessConfig(default_workers=8)
with MeshHarness(config) as harness:
    harness.wait_ready(timeout=60)
    
    # Run tests against the mesh
    endpoint = harness.coordinator_endpoint()
    # → "localhost:50051"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DISTENSOR_HUB_ENDPOINT` | `coordinator:50051` | Hub gRPC endpoint |
| `DISTENSOR_CHECKPOINT_DIR` | `/checkpoints` | Checkpoint output directory |
| `DISTENSOR_AUTH_ENABLED` | `0` | Enable authentication |
| `DISTENSOR_API_KEY` | - | API key for authentication |
| `WORKER_ID` | `$HOSTNAME` | Worker node ID |
| `COORDINATOR_ENDPOINT` | `coordinator:50051` | Hub endpoint (workers) |

## Makefile Targets

### Standalone Mode

| Target | Description |
|--------|-------------|
| `make sandbox-up` | Start coordinator + 8 workers + runner |
| `make sandbox-down` | Stop all containers and clean up volumes |
| `make sandbox-logs` | Tail logs from all containers |
| `make sandbox-scenario SCENARIO=X` | Run a scenario |

### Cloud Mode

| Target | Description |
|--------|-------------|
| `make sandbox-cloud-up` | Start cloud hub + API + workers + infrastructure |
| `make sandbox-cloud-down` | Stop all containers and clean up volumes |
| `make sandbox-cloud-logs` | Tail logs from all containers |
| `make sandbox-cloud-migrate` | Run database migrations |
| `make sandbox-cloud-scenario SCENARIO=X` | Run a scenario against cloud hub |

**Available Scenarios:**
- `dp_only`, `tp_only`, `dp_tp_pp` — Internal scenarios using SandboxOrchestrator
- `user_loop_dp`, `user_loop_tp`, `user_loop_3d` — User integration scenarios showing public APIs

## Debugging

### View worker logs

```bash
# All workers
docker compose -p distensor -f sandbox/docker-compose.yml logs -f

# Specific worker
docker logs distensor_worker_0 -f
```

### Exec into a container

```bash
docker exec -it distensor_runner bash
docker exec -it distensor_worker_0 bash
```

### Check worker registration

```bash
docker logs distensor_coordinator 2>&1 | grep -i register
```

### Run arbitrary Python in runner

```bash
docker compose -p distensor -f sandbox/docker-compose.yml exec runner python -c "
from distensor.comm import ClientManager, ClientConfig
client = ClientManager(ClientConfig(endpoint='coordinator:50051', insecure=True))
nodes = client.mesh.list_nodes()
print(f'Registered nodes: {[n.node_id for n in nodes.nodes]}')
"
```
