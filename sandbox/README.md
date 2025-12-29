# disTensor Sandbox

Docker-based distributed training sandbox using production `distensor` modules.

## Quick Start

```bash
# Start all containers
make sandbox-up

# Run a training scenario
make sandbox-scenario SCENARIO=dp_only      # Data Parallel (2 workers)
make sandbox-scenario SCENARIO=tp_only      # Tensor Parallel (2 workers)
make sandbox-scenario SCENARIO=dp_tp_pp     # Full 3D Parallel (8 workers)

# View logs
make sandbox-logs

# Cleanup
make sandbox-down
```

## Architecture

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
│  │                   │      │  │ pp=0   │  │ pp=0   │       │ pp=1   │  │  │
│  └─────────┬─────────┘      │  └───┬────┘  └───┬────┘       └───┬────┘  │  │
│            │                │      └───────────┴── P2P Mesh ───┴────────┤  │
│            │                └────────────────────────────────────────────┘  │
│  ┌─────────┴─────────┐                                                      │
│  │      Runner       │   Executes scenarios using production Trainer        │
│  │                   │   and DistributedModel, DistributedOptimizer         │
│  │  • Orchestrator   │                                                      │
│  │  • Scenarios      │                                                      │
│  └───────────────────┘                                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Components

| Service | Port | Description |
|---------|------|-------------|
| `coordinator` | 50051 | Hub with Mesh/Sync/Training gRPC services |
| `runner` | - | Scenario execution (uses `SandboxOrchestrator`) |
| `worker_0..7` | 50060-50067 (gRPC), 50070-50077 (P2P) | Compute nodes |

## Scenarios

### DP-Only: Data Parallelism

2 workers, each holding a full model replica. Gradients are all-reduced across replicas.

```bash
make sandbox-scenario SCENARIO=dp_only
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)`

### TP-Only: Tensor Parallelism

2 workers, each holding half the model weights (column/row sharding).

```bash
make sandbox-scenario SCENARIO=tp_only
```

**Config:** `ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1)`

### DP+TP+PP: Full 3D Parallelism

8 workers in a 2×2×2 topology combining all three parallelism strategies.

```bash
make sandbox-scenario SCENARIO=dp_tp_pp
```

**Config:** `ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)`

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

| Target | Description |
|--------|-------------|
| `make sandbox-up` | Start coordinator + 8 workers + runner |
| `make sandbox-down` | Stop all containers and clean up volumes |
| `make sandbox-logs` | Tail logs from all containers |
| `make sandbox-scenario SCENARIO=X` | Run a scenario (dp_only, tp_only, dp_tp_pp) |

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
