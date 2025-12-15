# Sandbox Mesh Emulator

Docker-based mesh emulator for 4D parallelism integration testing. Provides a coordinator + 8 workers with full gRPC services, P2P communication, network shaping, and observability.

## Quick Start

```bash
# Start coordinator + 8 workers (2 DP x 2 TP x 2 PP)
make sandbox-up

# View logs
make sandbox-logs

# Run sync integration tests
make sandbox-test

# Run ALL tests (including mesh integration & network shaping)
SANDBOX_RUNNING=1 make sandbox-test

# Show observer demo (visualize sync operations)
make sandbox-demo

# Stop
make sandbox-down
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Docker Compose                               │
│  ┌──────────────────┐    ┌────────────────────────────────────┐ │
│  │   Coordinator    │    │        8 Workers (2x2x2)           │ │
│  │  + SyncService   │◄───│  + P2PService (port 50053)         │ │
│  │  - AssignTopology│    │  + TensorBuffer                    │ │
│  │  - GetTopology   │    │  + SyncEventLogger                 │ │
│  │  - GetSyncEvents │    │  - ForwardMicrobatch               │ │
│  └──────────────────┘    │  - BackwardMicrobatch              │ │
│                          │  - SyncGradients                   │ │
│                          └────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
         ▲
         │
    ┌────┴─────┐
    │ Harness  │ ◄─── SyncTestHarness
    │ Observer │ ◄─── SyncObserver
    └──────────┘
```

## Worker Grid (2x2x2)

```
PP Stage 0          PP Stage 1
┌─────┬─────┐      ┌─────┬─────┐
│ w0  │ w1  │ ──►  │ w2  │ w3  │   DP Rank 0
│tp=0 │tp=1 │      │tp=0 │tp=1 │
├─────┼─────┤      ├─────┼─────┤
│ w4  │ w5  │ ──►  │ w6  │ w7  │   DP Rank 1
│tp=0 │tp=1 │      │tp=0 │tp=1 │
└─────┴─────┘      └─────┴─────┘

TP groups (horizontal within stage): {w0,w1}, {w4,w5}, {w2,w3}, {w6,w7}
PP transfers (arrows): Stage 0 → Stage 1
DP groups (vertical across stages): {w0,w2,w4,w6}, {w1,w3,w5,w7}
```

## Directory Structure

```
sandbox/
├── coordinator/
│   ├── server.py            # Main gRPC server
│   ├── sync_service.py      # SyncService for 4D topology
│   ├── mesh_service.py      # MeshService + WorkerRegistry
│   ├── job_service.py       # JobService
│   ├── training_service.py  # TrainingService
│   └── checkpoint_service.py# CheckpointService
├── worker/
│   └── server.py            # WorkerService + P2P
├── harness.py               # Base test orchestration API
├── sync_harness.py          # 4D sync test orchestration
├── sync_observer.py         # Sync event observability
├── network.py               # Network shaping (tc/iptables)
├── docker-compose.yml       # 8 workers (2x2x2)
└── Dockerfile.*             # Container definitions
```

## Python Harness API

```python
from sandbox.sync_harness import SyncTestHarness

with SyncTestHarness() as harness:
    # Set up 4D topology
    topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
    
    # Get worker groups
    tp_group = harness.get_tp_group(dp_rank=0, pp_stage=0)
    dp_group = harness.get_dp_group(tp_rank=0, pp_stage=0)
    
    # Simulate sync operations
    harness.simulate_forward_pass(micro_batch_id=0)
    harness.simulate_backward_pass(micro_batch_id=0)
    harness.simulate_dp_sync()
    
    # Fault injection
    harness.kill_worker(0)
    harness.restart_worker(0)
    
    # Network shaping
    harness.add_latency("worker_0", 50)  # 50ms latency
    harness.partition_network([["worker_0"], ["worker_1"]])
    harness.heal_network()
```

## SyncObserver for Metrics

```python
from sandbox.sync_observer import SyncObserver

observer = SyncObserver()

# Observe events
for event in sync_events:
    observer.observe(event)

# Get summary
summary = observer.get_summary()
print(f"Total events: {summary['total_events']}")
print(f"Throughput: {summary['throughput_mbps']:.2f} Mbps")

# Print visual timeline of operations
observer.print_timeline()

# Print dataflow showing from → to
observer.print_dataflow()

# Print operations for a specific worker
observer.print_worker_view("worker_0")

# Export to JSON
observer.export_json("sync_report.json")
```

**Example Output - Timeline:**
```
================================================================================
SYNC OPERATION TIMELINE
================================================================================
      TIME │       OP        │           FLOW            │       SIZE │      DUR
--------------------------------------------------------------------------------
    0.000s │ → PP Send       │ [0.0.0] → [0.0.1]         │     1.0KB │   1.2ms
    0.002s │ → TP AllReduce  │ [worker_0, worker_1]      │     2.0KB │   0.8ms
    0.005s │ ← PP Send       │ [0.0.1] → [0.0.0]         │     1.0KB │   1.1ms
    0.010s │ ↔ DP AllReduce  │ [worker_0, worker_4]      │     4.0KB │   2.3ms
================================================================================
```

**Example Output - Dataflow:**
```
================================================================================
DATAFLOW VISUALIZATION
================================================================================

▶ FORWARD PASS:
  PP Send:
    [0.0.0] → [0.0.1]                     1.0KB (1.2ms)
    [0.1.0] → [0.1.1]                     1.0KB (1.3ms)
  TP AllReduce:
    [worker_0, worker_1]                  2.0KB (0.8ms)

◀ BACKWARD PASS:
  PP Send:
    [0.0.1] → [0.0.0]                     1.0KB (1.1ms)
  TP AllReduce:
    [worker_2, worker_3]                  2.0KB (0.9ms)

↔ DP GRADIENT SYNC:
  DP AllReduce:
    [worker_0, worker_4]                  4.0KB (2.3ms)
================================================================================
```

## Dataflow: Forward, Backward, and Sync

### Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Training Iteration Dataflow                          │
│                                                                              │
│  ┌─────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐  │
│  │  Input  │───►│   Forward   │───►│  Backward   │───►│    DP Sync       │  │
│  │  Data   │    │    Pass     │    │    Pass     │    │  (AllReduce)     │  │
│  └─────────┘    └─────────────┘    └─────────────┘    └──────────────────┘  │
│       │               │                  │                    │             │
│       ▼               ▼                  ▼                    ▼             │
│  TensorBuffer    PP Transfer +      PP Transfer +      DP AllReduce         │
│                  TP AllReduce       TP AllReduce       across replicas      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Forward Pass Flow (Stage 0 → Stage 1)

```
  Stage 0 Workers              Stage 1 Workers
  ┌─────────────┐              ┌─────────────┐
  │   Worker 0  │──────────────│   Worker 2  │
  │  (tp=0)     │  PP Transfer │  (tp=0)     │
  │             │  activation  │             │
  └──────┬──────┘              └──────┬──────┘
         │ TP AllReduce               │ TP AllReduce
  ┌──────┴──────┐              ┌──────┴──────┐
  │   Worker 1  │──────────────│   Worker 3  │
  │  (tp=1)     │  PP Transfer │  (tp=1)     │
  └─────────────┘              └─────────────┘
```

### Backward Pass Flow (Stage 1 → Stage 0)

```
  Stage 1 Workers              Stage 0 Workers
  ┌─────────────┐              ┌─────────────┐
  │   Worker 2  │──────────────│   Worker 0  │
  │  (tp=0)     │  PP Transfer │  (tp=0)     │
  │             │  gradient    │             │
  └──────┬──────┘              └──────┬──────┘
         │ TP AllReduce               │ TP AllReduce
  ┌──────┴──────┐              ┌──────┴──────┐
  │   Worker 3  │──────────────│   Worker 1  │
  │  (tp=1)     │  PP Transfer │  (tp=1)     │
  └─────────────┘              └─────────────┘
```

### DP Gradient Sync (AllReduce)

```
  DP Rank 0           DP Rank 1
  ┌─────────┐        ┌─────────┐
  │Worker 0 │◄──────►│Worker 4 │  DP Group (tp=0, pp=0)
  └─────────┘        └─────────┘
                 ▲
                 │ Ring AllReduce
                 ▼
  ┌─────────┐        ┌─────────┐
  │Worker 1 │◄──────►│Worker 5 │  DP Group (tp=1, pp=0)
  └─────────┘        └─────────┘
```

### File Reference

| Component | File | Key Classes/Functions |
|-----------|------|----------------------|
| Tensor Storage | `sandbox/worker/server.py` | `TensorBuffer` |
| Forward/Backward | `sandbox/worker/server.py` | `_handle_forward/backward_microbatch()` |
| PP Transfer | `distensor/sync/pp_transfer.py` | `PPTransferExecutor` |
| TP AllReduce | `distensor/sync/tp_sync.py` | `TPSyncExecutor` |
| DP AllReduce | `distensor/sync/dp_sync.py` | `DPSyncExecutor` |
| P2P Service | `sandbox/worker/server.py` | `P2PServiceImpl` |
| Comm Backend | `distensor/sync/comm_backend.py` | `CommBackend` |
| Proto Messages | `distensor/proto/sync.proto` | `P2PTensorTransfer`, `SyncEvent` |
| Harness API | `sandbox/sync_harness.py` | `SyncTestHarness` |
| Observer | `sandbox/sync_observer.py` | `SyncObserver`, `SyncMetrics` |
| Event Logger | `sandbox/coordinator/sync_service.py` | `SyncEventLogger` |

## Integration Tests

### Sync Tests (`test_sync_integration.py`)

| Test Class | Coverage |
|------------|----------|
| `TopologyAssignmentTest` | 4D topology setup and worker positioning |
| `TPAllReduceTest` | Tensor parallel AllReduce operations |
| `PPTransferTest` | Pipeline parallel activation/gradient transfer |
| `DPGradientSyncTest` | Data parallel gradient synchronization |
| `Full4DTest` | Complete 2x2x2 forward/backward cycle |
| `SyncObserverTest` | Observer metrics and visualization |
| `NetworkConditionsTest` | Sync under latency and packet loss |

### Mesh Integration Tests (`test_mesh_integration.py`)

| Test Class | Coverage |
|------------|----------|
| `QueryMeshIntegrationTest` | `query_mesh()` against coordinator |
| `CheckAvailabilityIntegrationTest` | Feasibility with actual workers |
| `CacheIntegrationTest` | Cache behavior with real endpoint |
| `FeasibilityIntegrationTest` | `analyze_config_feasibility()` |
| `CostEstimationIntegrationTest` | `estimate_cost()` in sandbox |
| `FaultScenarioTest` | Mesh reflects worker changes |

### Network Shaping Tests (`test_network_shaping.py`)

| Test Class | Coverage |
|------------|----------|
| `NetworkConfigTest` | Network config defaults/custom |
| `NetworkShapingTest` | Add latency, packet loss, heal |
| `NetworkPartitionTest` | Network partition simulation |

### Running Tests

```bash
# Run all tests (sync tests run, others skipped by default)
make sandbox-test

# Run mesh integration + network shaping tests too
SANDBOX_RUNNING=1 make sandbox-test
```

## Worker Ports

Each worker exposes two ports:
- **Worker port (50052)**: Standard WorkerService
- **P2P port (50053)**: Direct worker-to-worker communication

Host port mapping:
- Worker 0: 50060 (worker), 50070 (P2P)
- Worker 1: 50061 (worker), 50071 (P2P)
- ... and so on

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SKIP_DOCKER_TESTS` | `1` | Set to `0` to run Docker-dependent tests |
| `GPU_TYPE` | `A100` | Simulated GPU type for workers |
| `GPU_MEMORY_GB` | `40` | Simulated GPU memory |
| `COORDINATOR_ENDPOINT` | - | Worker → Coordinator connection |
| `DP_RANK`, `TP_RANK`, `PP_STAGE` | - | Worker's 4D position |
