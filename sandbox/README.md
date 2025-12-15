# Sandbox Mesh Emulator

Docker-based mesh emulator for integration testing. Provides a coordinator + N workers with full gRPC service stubs, network shaping, and fault injection.

## Quick Start

```bash
# Start coordinator + 2 workers
make sandbox-up

# Scale to 4 workers
make sandbox-scale

# View logs
make sandbox-logs

# Run tests
SANDBOX_RUNNING=1 make sandbox-test

# Stop
make sandbox-down
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Docker Compose                      │
│  ┌──────────────────┐    ┌────────────────────────┐ │
│  │   Coordinator    │    │       Workers (N)      │ │
│  │  - MeshService   │◄───│  - WorkerService       │ │
│  │  - JobService    │    │  - Heartbeat           │ │
│  │  - TrainingServ  │    │  - Command execution   │ │
│  │  - CheckpointServ│    └────────────────────────┘ │
│  └──────────────────┘                               │
│         ▲                                           │
└─────────│───────────────────────────────────────────┘
          │
    ┌─────┴─────┐
    │  Python   │
    │  Client   │
    └───────────┘
```

## Directory Structure

```
sandbox/
├── coordinator/
│   ├── server.py            # Main gRPC server
│   ├── mesh_service.py      # MeshService + WorkerRegistry
│   ├── job_service.py       # JobService + JobRegistry
│   ├── training_service.py  # TrainingService (mock metrics)
│   └── checkpoint_service.py# CheckpointService (mock storage)
├── worker/
│   └── server.py            # WorkerService implementation
├── harness.py               # Python test orchestration API
├── network.py               # Network shaping (tc/iptables)
├── docker-compose.yml       # Default: 1 coord + 2 workers
├── docker-compose.scale.yml # Scale: mixed GPU types
└── swarm-stack.yml          # Docker Swarm (optional)
```

## Python Harness API

```python
from sandbox.harness import MeshHarness

with MeshHarness() as harness:
    # Get coordinator endpoint
    endpoint = harness.coordinator_endpoint()  # "localhost:50051"
    
    # Fault injection
    harness.kill_worker(0)
    harness.restart_worker(0)
    harness.kill_coordinator()
    harness.restart_coordinator()
    
    # Network shaping
    harness.add_latency("worker", 100)  # 100ms latency
    harness.add_packet_loss("worker", 5.0)  # 5% loss
    harness.partition_network([["coord"], ["worker-1", "worker-2"]])
    harness.heal_network()
```

## Extending the Sandbox

As you build out the distributed training system, extend the sandbox as follows:

### Adding New Service Methods

1. **Update proto definitions** in `distensor/proto/`
2. **Regenerate** with `make proto`
3. **Implement stub** in the appropriate `sandbox/coordinator/*_service.py`

Example (adding a new RPC to MeshService):

```python
# sandbox/coordinator/mesh_service.py
class MeshServiceImpl(MeshServiceServicer):
    def NewMethod(self, request, context):
        del context  # unused
        # Return mock/stub response
        return NewMethodResponse(success=True)
```

### Adding Worker Capabilities

When implementing new worker features (Plan 06+), extend `sandbox/worker/server.py`:

```python
class WorkerServiceImpl(WorkerServiceServicer):
    def ExecuteNewCommand(self, request, context):
        # Simulate execution time
        time.sleep(0.01)
        return CommandResult(success=True)
```

### Adding Realistic State

For Plans 04+ (Mesh Discovery, Graph Analysis), add state tracking:

```python
# sandbox/coordinator/mesh_service.py
class WorkerRegistry:
    def __init__(self):
        self._workers = {}
        self._capabilities = {}  # Add capability tracking
    
    def register_capabilities(self, worker_id, caps):
        self._capabilities[worker_id] = caps
```

### Network Simulation

For testing topology-aware logic (Plan 04), use network shaping:

```python
from sandbox.network import NetworkController, add_latency

controller = NetworkController()
# Simulate cross-region latency
controller.add_cross_region_latency(
    containers, 
    region_a=["worker-1"], 
    region_b=["worker-2"], 
    latency_ms=50
)
```

### Adding New Test Scenarios

Add tests in `tests/sandbox/`:

```python
# tests/sandbox/test_new_feature.py
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox")
class NewFeatureTest(absltest.TestCase):
    def setUp(self):
        from sandbox.harness import MeshHarness
        self.harness = MeshHarness()
    
    def test_feature(self):
        # Your test here
        pass
```

## Mesh Discovery Integration

The `distensor.mesh` module integrates with the sandbox for realistic testing:

```python
import distensor as ds

# Initialize in sandbox mode
ds.init(mode="sandbox", api_key="test-key")

# Query real coordinator
mesh = ds.query_mesh()
print(f"Workers: {mesh.total_workers}")
print(f"GPUs: {mesh.gpu_breakdown}")

# Check availability against real mesh
config = ds.ParallelConfig(data_parallel=4)
avail = ds.check_availability(config)
print(f"Feasible: {avail.feasible}")
```

### Mesh Integration Tests

Located in `tests/sandbox/test_mesh_integration.py`:

| Test Class | Coverage |
|------------|----------|
| `QueryMeshIntegrationTest` | `query_mesh()` against real coordinator |
| `CheckAvailabilityIntegrationTest` | Feasibility with actual workers |
| `CacheIntegrationTest` | Cache behavior with real endpoint |
| `FeasibilityIntegrationTest` | `analyze_config_feasibility()` |
| `CostEstimationIntegrationTest` | `estimate_cost()` in sandbox |

### Fault Injection Tests

Located in `tests/sandbox/test_mesh_fault_injection.py`:

```python
# Uses MeshHarness to start/stop containers
class MeshHarnessFaultInjectionTest:
    def test_mesh_reflects_killed_worker(self):
        mesh_before = ds.query_mesh()
        self.harness.kill_worker(0)
        mesh_after = ds.query_mesh(force_refresh=True)
        # Verify mesh reflects the change
```

Run fault injection tests:
```bash
SKIP_DOCKER_TESTS=0 python -m unittest tests.sandbox.test_mesh_fault_injection -v
```

## Milestones Checklist

- [x] **A: Smoke test** - Coordinator + 2 workers; client connects
- [x] **B: Scale out** - 4-8 workers; stability tests
- [x] **C: Fault injection** - Kill/restart workers and coordinator
- [x] **D: Network shaping** - Latency, packet loss, partitions
- [ ] **E: Swarm mode** - Convert to swarm for scheduling realism

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SANDBOX_RUNNING` | `0` | Set to `1` to run Docker-dependent tests |
| `GPU_TYPE` | `A100` | Simulated GPU type for workers |
| `GPU_MEMORY_GB` | `40` | Simulated GPU memory |
| `COORDINATOR_ENDPOINT` | - | Worker → Coordinator connection |

