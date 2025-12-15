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

## Design

### Architecture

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

### Worker Topology

Workers are organized in a 3D grid: `(dp_rank, tp_rank, pp_stage)`.

```
Example: 2 DP × 2 TP × 2 PP = 8 workers

PP Stage 0          PP Stage 1
┌─────┬─────┐      ┌─────┬─────┐
│ w0  │ w1  │ ──►  │ w4  │ w5  │   DP Rank 0
│tp=0 │tp=1 │      │tp=0 │tp=1 │
├─────┼─────┤      ├─────┼─────┤
│ w2  │ w3  │ ──►  │ w6  │ w7  │   DP Rank 1
│tp=0 │tp=1 │      │tp=0 │tp=1 │
└─────┴─────┘      └─────┴─────┘

TP groups (horizontal): {w0,w1}, {w2,w3}, {w4,w5}, {w6,w7}
PP stages (arrows):     Stage 0 → Stage 1
DP groups (vertical):   {w0,w2,w4,w6}, {w1,w3,w5,w7}
```

### Data Flow

1. **Forward Pass**
   - Input batch split across DP replicas
   - Each DP replica processes micro-batches through PP stages
   - TP sync (AllReduce) after row-parallel layers within each stage
   - PP transfer (P2P) passes activations to next stage

2. **Backward Pass**
   - Gradients flow backward through PP stages
   - TP sync for gradient accumulation within stages
   - PP transfer passes gradients to previous stage

3. **Optimizer Step**
   - DP sync (AllReduce) aggregates gradients across all DP replicas
   - Each worker updates its parameter shard

### Communication Algorithms

| Operation | Algorithm | Complexity | When Used |
|-----------|-----------|------------|-----------|
| TP AllReduce | Ring | O(n×d/p) | Small groups (2-8) |
| DP AllReduce | Ring/Tree | O(n×d/p) | Large groups, tolerant |
| PP Transfer | Point-to-point | O(d) | Adjacent stages |

Where `n` = group size, `d` = data size, `p` = parallelism.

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
| `comm_backend.py` | Network transport | `CommBackend`, `DistributedAllReduce`, `DistributedPPTransfer` |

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

2. **Update `WorkerTopology`**:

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

### Custom AllReduce Algorithms

To add a new AllReduce algorithm:

1. **Implement in `comm_backend.py`**:

```python
class ButterflyAllReduce:
    """Butterfly pattern AllReduce for power-of-2 groups."""

    def allreduce(self, tensor: torch.Tensor, worker_ids: list[str], op: ReduceOp) -> torch.Tensor:
        # Butterfly algorithm implementation
        ...
```

2. **Add selection logic to `CommBackend`**:

```python
def get_allreduce_backend(self, group_key: str, worker_ids: list[str], local_rank: int):
    n = len(worker_ids)
    if n > 1 and (n & (n - 1)) == 0:  # Power of 2
        return ButterflyAllReduce(...)
    return DistributedAllReduce(...)  # Default ring
```

### Modifying TP Sync Point Detection

TP sync points are detected based on `TensorParallelSpec`. To customize:

1. **Edit `detect_tp_sync_points()` in `tp_sync.py`**:

```python
def detect_tp_sync_points(
    model: nn.Module,
    tp_spec: TensorParallelSpec | None,
    custom_sync_layers: list[str] | None = None,  # Add custom parameter
) -> list[TPSyncPoint]:
    sync_points = []
    
    # Standard detection
    if tp_spec:
        for name, shard in tp_spec.shards.items():
            if _needs_allreduce(shard):
                sync_points.append(TPSyncPoint(...))
    
    # Custom sync points
    if custom_sync_layers:
        for layer_name in custom_sync_layers:
            sync_points.append(TPSyncPoint(
                layer_name=layer_name,
                sync_type="custom",
                ...
            ))
    
    return sync_points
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

## Integration Points

| Component | Uses | For |
|-----------|------|-----|
| `DistributedModel.forward_backward()` | TP sync, PP transfer | Activation sync during compute |
| `DistributedOptimizer.step()` | DP sync | Gradient aggregation |
| `primitives/` | AllReduce algorithms | Underlying collective ops |
| `comm/p2p.py` | P2PManager | Network transport |
| `proto/worker.proto` | Message definitions | Wire format |

---

## Testing

```bash
# Run sync module tests
uv run python -m unittest discover -s tests/sync

# Run specific test file
uv run python -m unittest tests.sync.test_coordinator

# Run all tests via make
make test
```

### Test Structure

```
tests/sync/
├── __init__.py
├── test_groups.py         # WorkerTopology, group tests
├── test_tp_sync.py        # TP sync detection, execution
├── test_pp_transfer.py    # PP buffer, transfer tests
├── test_dp_sync.py        # DP gradient sync tests
├── test_coordinator.py    # Integration tests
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
- Use `pp_stage.has_next` to check before sending

**Gradient mismatch after DP sync**
- Ensure all DP replicas call `dp_sync_gradients` with same parameter names
- Verify `all_grads` list is ordered consistently across workers

### Debug Utilities

```python
# Inspect topology
print(coordinator.topology.to_dict())

# Check group membership
tp_group = coordinator.topology.get_tp_group(dp_rank=0, pp_stage=0)
print(f"TP group workers: {tp_group.worker_ids}")

# Verify sync points
from distensor.sync import detect_tp_sync_points
sync_points = detect_tp_sync_points(model, tp_spec)
for sp in sync_points:
    print(f"{sp.layer_name}: {sp.sync_type}")
```
