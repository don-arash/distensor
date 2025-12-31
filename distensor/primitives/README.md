# Collective Primitives

This module provides collective communication primitives for distributed training. It defines the algorithm specifications and simulation-mode implementations that serve as the **algorithmic foundation** for the `distensor.sync` runtime layer.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              User-Facing API                                 │
│          (Trainer, DistributedOptimizer, DistributedModel)                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                             Sync Layer                                       │
│  distensor.sync: TPSyncExecutor, DPSyncExecutor, ring_allreduce, CommBackend│
│  - Uses primitives for algorithm selection and time estimation              │
│  - Implements actual distributed execution over P2P/gRPC                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Primitives Layer (this module)                     │
│  - Algorithm definitions and abstractions                                    │
│  - Simulation-mode execution (single process with all_tensors)              │
│  - Time estimation for scheduling                                           │
│  - Topology-aware algorithm selection                                       │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Module Structure

```
distensor/primitives/
├── __init__.py         # Public exports (196 exports in __all__)
├── base.py             # Abstract base classes and data types
├── topology.py         # Network topology modeling and algorithm selection
├── allreduce.py        # AllReduce implementations (6 algorithms)
├── allgather.py        # AllGather implementations (4 algorithms)
├── scatter.py          # Scatter (2) and Broadcast (3) implementations
├── reducescatter.py    # ReduceScatter implementations (3 algorithms)
├── compression.py      # Gradient compression strategies (4 compressors)
└── registry.py         # Custom collective registration system
```

## Design Choices

### 1. Simulation-First Design

All primitive algorithms support **simulation mode** via the `all_tensors` keyword argument:

```python
from distensor.primitives import create_allreduce, CollectiveContext, Participant

# Create participants and context
participants = [Participant(worker_id=f"w{i}", rank=i) for i in range(4)]
context = CollectiveContext(participants=participants)

# Simulation mode: provide all tensors from all ranks
allreduce = create_allreduce("ring")
all_tensors = [torch.randn(100) for _ in range(4)]  # One per rank
result = allreduce.execute(tensors[0], context, all_tensors=all_tensors)
```

**Rationale**: This enables:
- Unit testing without network infrastructure
- Algorithm verification in a single process
- Scheduler dry-runs for planning
- Development without a full cluster

**Production Implication**: Primitives do **not** implement actual distributed communication. Real distributed execution is handled by `distensor.sync` using P2P/gRPC.

### 2. Separation of Algorithm from Transport

Primitives define **what** operations do algorithmically, while `distensor.sync` defines **how** data moves between nodes.

| Layer | Responsibility | Example |
|-------|----------------|---------|
| `primitives` | Algorithm logic, time estimation | Ring AllReduce = reduce-scatter + all-gather |
| `sync` | P2P communication, serialization | `ring_allreduce()` over gRPC transfers |

**Rationale**: Decouples algorithm research from transport implementation. New algorithms can be added to primitives without changing the communication layer.

### 3. Topology-Aware Algorithm Selection

The `NetworkTopology` class models network characteristics and guides algorithm selection:

```python
from distensor.primitives import NetworkTopology, select_optimal_algorithm

topology = NetworkTopology.homogeneous(n_participants=8, bandwidth_gbps=25.0, latency_ms=0.5)
best_algo = select_optimal_algorithm(tensor_size_bytes=100_000_000, topology=topology)
# Returns "ring" for large tensors on homogeneous networks
```

**Selection Heuristics**:

| Condition | Recommended Algorithm | Reason |
|-----------|----------------------|--------|
| Small tensors (<1MB) | Tree or Direct | Latency-bound, fewer round trips |
| Large tensors (>1MB) | Ring | Bandwidth-bound, optimal throughput |
| Heterogeneous network | Hierarchical | Adapts to mixed link speeds |
| High latency (>10ms) | Tree | Fewer synchronization barriers |
| Power-of-2 group size | Recursive Halving-Doubling | Optimal step complexity |

### 4. Mandatory Time Estimation

Every collective implementation **must** provide `estimate_time()`:

```python
class MyAllReduce(AllReduceOp):
    def estimate_time(self, tensor_size_bytes: int, context: CollectiveContext) -> float:
        """Estimate execution time in seconds."""
        topology = NetworkTopology.from_participants(context.participants)
        return topology.estimate_ring_time(tensor_size_bytes)
```

**Production Implication**: Time estimates are used by:
- The scheduler for operation ordering
- Overlap planning (compute-communication overlap)
- Bottleneck detection in profiling
- Algorithm auto-selection

### 5. Compression as a Wrapper

Gradient compression is orthogonal to collective algorithms. Use `CompressedAllReduce` to wrap any base algorithm:

```python
from distensor.primitives import create_compressed_allreduce

# TopK compression with ring allreduce
compressed_ar = create_compressed_allreduce(
    algorithm="ring",
    compressor="topk",
    compression_ratio=0.01,  # Keep top 1%
    error_feedback=True,
)
```

**Available Compressors**:

| Compressor | Compression Ratio | Use Case |
|------------|-------------------|----------|
| `topk` | ~50-100x (1% ratio) | Sparse gradients, preserves largest |
| `randomk` | ~50-100x (1% ratio) | Unbiased sampling with error feedback |
| `quantize` | 4x (8-bit) to 32x (1-bit) | All gradients, reduced precision |
| `1bit` | 32x | Extreme compression, sign-only |

**Production Implication**: Error feedback state (`_error_buffer`) accumulates across iterations. Call `compressor.reset_state()` between training jobs or when resuming from checkpoint.

### 6. Extensible Registry

Custom collectives can be registered and used via configuration:

```python
from distensor.primitives import register_collective, AllReduceOp

@register_collective("my_custom_allreduce")
class MyCustomAllReduce(AllReduceOp):
    @property
    def name(self) -> str:
        return "my_custom_allreduce"
    
    def execute(self, tensor, context, **kwargs):
        # Custom algorithm
        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)
        raise NotImplementedError("Distributed mode not implemented")
    
    def estimate_time(self, tensor_size_bytes, context):
        return 0.001  # 1ms estimate

# Later, retrieve by name
from distensor.primitives import get_allreduce
cls = get_allreduce("my_custom_allreduce")
```

---

## Downstream Usage

### 1. Tensor Parallel Synchronization (`distensor.sync.tp_sync`)

`TPSyncExecutor` uses primitives for TP AllReduce/AllGather within tensor-parallel groups:

```python
# From distensor/sync/tp_sync.py
from distensor.primitives import (
    CollectiveContext, Participant, ReduceOp,
    create_allgather, create_allreduce,
)

class TPSyncExecutor:
    def allreduce(self, tensor, reduce_op=ReduceOp.SUM, all_tensors=None, sync_id=""):
        # Simulation mode: uses primitives directly
        if all_tensors is not None:
            allreduce = create_allreduce(self.algorithm, reduce_op)
            return allreduce.execute(tensor, self._context, all_tensors=all_tensors)
        
        # Distributed mode: uses P2P via ring_allreduce
        if self.p2p_managers is not None:
            return self._distributed_allreduce(tensor, reduce_op, sync_id)
```

**Integration Pattern**: Primitives provide the algorithm interface; actual P2P execution is in `ring_allreduce()`.

### 2. Data Parallel Synchronization (`distensor.sync.dp_sync`)

`DPSyncExecutor` synchronizes gradients across DP replicas:

```python
# From distensor/sync/dp_sync.py
class DPSyncExecutor:
    def sync_gradients(self, gradients, all_gradients=None):
        allreduce = create_allreduce(self.algorithm, ReduceOp.SUM)
        synced = {}
        for param_name, grad in gradients.items():
            if all_gradients is not None:
                result = allreduce.execute(grad, self._context, all_tensors=all_gradients[param_name])
            else:
                result = allreduce.execute(grad, self._context)
            synced[param_name] = result / self.dp_degree  # Average
        return synced
```

### 3. Gradient Synchronization (`distensor.optim.grad_sync`)

`GradientSynchronizer` uses primitives for bucketed gradient AllReduce:

```python
# From distensor/optim/grad_sync.py
class GradientSynchronizer:
    def __init__(self, algorithm="ring", bucket_size_mb=25.0):
        self._allreduce = create_allreduce(algorithm, reduce_op=ReduceOp.AVG)
    
    def _sync_bucketed(self, params, context):
        for bucket in buckets:
            flat_grad = bucket.flatten()
            synced = self._allreduce.execute(flat_grad, context)
            bucket.unflatten(synced)
```

**Production Note**: Bucket size of 25MB is a good default. Larger buckets amortize latency but increase memory; smaller buckets reduce memory but increase overhead.

### 4. Gradient Clipping (`distensor.optim.clipping`)

Global gradient norms require AllReduce across DP replicas:

```python
# From distensor/optim/clipping.py
def compute_global_grad_norm(parameters, context, norm_type=2.0):
    local_norm = compute_grad_norm(parameters, norm_type)
    
    if context is None or context.world_size <= 1:
        return local_norm
    
    # For p-norm: sum(local_norm^p) across workers
    local_norm_p = local_norm.pow(norm_type)
    allreduce = create_allreduce("ring", reduce_op=ReduceOp.SUM)
    global_norm_p = allreduce.execute(local_norm_p.unsqueeze(0), context).squeeze()
    return global_norm_p.pow(1.0 / norm_type)
```

### 5. Communication Backend (`distensor.sync.comm_backend`)

`CommBackend` wraps primitives with P2P connections for actual distributed execution:

```python
# From distensor/sync/comm_backend.py
class DistributedAllReduce:
    """Ring AllReduce using P2P connections."""
    
    def allreduce(self, tensor, worker_ids, reduce_op=ReduceOp.SUM):
        # Implements actual ring algorithm with send/recv
        for step in range(n - 1):
            # Send chunk to right neighbor
            right_conn.send(msg)
            # Receive from left neighbor
            recv_tensor = tensor_from_bytes(left_conn.receive(...))
            # Reduce
            chunks[recv_idx] = chunks[recv_idx] + recv_tensor
```

### 6. Ring AllReduce Runtime (`distensor.sync.ring_allreduce`)

The actual distributed ring allreduce uses `ReduceOp` from primitives:

```python
# From distensor/sync/ring_allreduce.py
from distensor.primitives import ReduceOp

def ring_allreduce(tensor, *, group_size, my_rank, send_chunk, recv_chunk, 
                   reduce_op=ReduceOp.SUM, sync_id, timeout_seconds=30.0):
    # Phase 1: Reduce-scatter
    for step in range(group_size - 1):
        send_chunk(send_to, out_sync, _serialize_tensor(chunks[send_idx]), step)
        payload = recv_chunk(in_sync, timeout_seconds)
        chunks[recv_idx] = chunks[recv_idx] + received
    
    # Phase 2: All-gather
    for step in range(group_size - 1):
        send_chunk(send_to, out_sync, _serialize_tensor(chunks[send_idx]), ...)
        chunks[recv_idx] = _deserialize_tensor(recv_chunk(...))
    
    result = torch.cat(chunks)[:numel].view(tensor.shape)
    if reduce_op == ReduceOp.AVG:
        result = result / group_size
    return result
```

---

## Production Implications

### 1. Simulation vs. Distributed Execution

| Mode | How to Use | When |
|------|------------|------|
| Simulation | Pass `all_tensors` kwarg | Testing, development, dry-runs |
| Distributed | Use `distensor.sync` executors | Production training |

Calling `execute()` without `all_tensors` raises `NotImplementedError` in primitives—this is intentional to fail fast rather than silently do nothing.

### 2. Memory Considerations

**Compression State**: `TopKCompressor`, `RandomKCompressor`, and `OneBitCompressor` maintain error feedback buffers equal to tensor size. For large models:

```python
# Clear error feedback between jobs
compressor.reset_state()

# Or create fresh compressor per training run
compressor = create_compressor("topk", ratio=0.01, error_feedback=True)
```

**Bucket Flattening**: `GradientBucket.flatten()` allocates a contiguous buffer. Ensure sufficient GPU memory headroom for the largest bucket (default 25MB).

### 3. Numerical Precision

**AVG vs SUM+Divide**: `ReduceOp.AVG` uses `torch.mean()` which may have slightly different numerical behavior than `SUM` followed by division. For reproducibility:

```python
# Explicit SUM + divide (more common in practice)
allreduce = create_allreduce("ring", reduce_op=ReduceOp.SUM)
result = allreduce.execute(tensor, context, all_tensors=all_tensors)
result = result / context.world_size
```

### 4. Timeout Handling

Time estimates from `estimate_time()` inform but do not enforce timeouts. Actual timeouts are managed at the sync layer:

```python
# In distensor.sync.ring_allreduce
payload = recv_chunk(in_sync, timeout_seconds)  # Default 30s
if payload is None:
    raise TimeoutError(f"Timed out waiting for allreduce chunk: {in_sync}")
```

**Production Recommendation**: Scale timeout based on tensor size and network conditions:

```python
# Rough heuristic: 1 second per 100MB + 10s base
timeout = 10.0 + (tensor_size_bytes / 100_000_000)
```

### 5. Algorithm Selection in Production

For most production workloads:

| Parallelism | Recommended Algorithm | Notes |
|-------------|----------------------|-------|
| DP (gradient sync) | `ring` | Large gradients, bandwidth-bound |
| TP (activation sync) | `ring` | Frequent, medium-sized tensors |
| Small groups (≤4) | `direct` | Lower latency for small groups |
| Mixed network | `hierarchical` | Optimize for local vs. cross-node |

---

## Testing

Run primitives tests:

```bash
make test-primitives
# Or directly:
uv run python -m pytest tests/primitives/ -v
```

Run all tests:

```bash
make test
```

---

## API Reference

### Core Types

| Type | Description |
|------|-------------|
| `CollectiveContext` | Execution context with participants, dtype, timeout |
| `Participant` | Worker info: worker_id, rank, device, connection |
| `ReduceOp` | Reduction operations: SUM, AVG, MIN, MAX, PRODUCT |
| `NetworkTopology` | Bandwidth/latency matrices, algorithm selection helpers |

### Factory Functions

| Function | Returns | Use |
|----------|---------|-----|
| `create_allreduce(algorithm, reduce_op)` | `AllReduceOp` | Create AllReduce with specified algorithm |
| `create_allgather(algorithm)` | `AllGatherOp` | Create AllGather |
| `create_scatter(algorithm, root)` | `ScatterOp` | Create Scatter from root |
| `create_broadcast(algorithm, root)` | `BroadcastOp` | Create Broadcast from root |
| `create_reducescatter(algorithm, reduce_op)` | `ReduceScatterOp` | Create ReduceScatter |
| `create_compressor(name, **kwargs)` | `Compressor` | Create gradient compressor |
| `create_compressed_allreduce(...)` | `CompressedAllReduce` | AllReduce with compression |

### Algorithm Registries

| Registry | Algorithms |
|----------|------------|
| `ALLREDUCE_ALGORITHMS` | ring, tree, recursive_halving_doubling, hierarchical, butterfly, direct |
| `ALLGATHER_ALGORITHMS` | ring, tree, direct, recursive_halving |
| `SCATTER_ALGORITHMS` | direct, tree |
| `BROADCAST_ALGORITHMS` | direct, tree, ring |
| `REDUCESCATTER_ALGORITHMS` | ring, direct, recursive_halving |
| `COMPRESSORS` | topk, randomk, quantize, 1bit |

### Selection Functions

| Function | Description |
|----------|-------------|
| `select_optimal_algorithm(tensor_size, topology)` | General algorithm selection |
| `select_allreduce_algorithm(tensor_size, topology)` | AllReduce-specific selection |
| `select_allgather_algorithm(tensor_size, topology)` | AllGather-specific selection |

---

## Extending Primitives

See the docstrings in `base.py` for the abstract interfaces. Key requirements:

1. **Inherit from the correct base class**: `AllReduceOp`, `AllGatherOp`, etc.
2. **Implement `name` property**: Unique identifier string
3. **Implement `execute()`**: Handle simulation mode via `all_tensors` kwarg
4. **Implement `estimate_time()`**: Return seconds estimate based on tensor size and topology
5. **Register in algorithm dict**: Add to `ALLREDUCE_ALGORITHMS` etc.
6. **Update factory function**: Handle algorithm-specific parameters

Example skeleton:

```python
class MyAllReduce(AllReduceOp):
    def __init__(self, reduce_op: ReduceOp = ReduceOp.SUM, my_param: int = 8):
        super().__init__(reduce_op)
        self.my_param = my_param

    @property
    def name(self) -> str:
        return "my_allreduce"

    def execute(self, tensor, context, **kwargs):
        if context.world_size == 1:
            return tensor.clone()
        
        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)
        
        raise NotImplementedError(
            f"{self.name} requires all_tensors for simulation or use distensor.sync"
        )

    def estimate_time(self, tensor_size_bytes, context):
        topology = NetworkTopology.from_participants(context.participants)
        # Your time model here
        return topology.estimate_ring_time(tensor_size_bytes) * 1.1  # 10% overhead

# Register
ALLREDUCE_ALGORITHMS["my"] = MyAllReduce
```
