# Plan 07: Collective Primitives - AllReduce, AllGather, Scatter

## Overview

Implement the collective communication primitives that enable gradient synchronization and tensor parallel operations. These primitives are the building blocks for distributed training communication and must support heterogeneous networks with varying bandwidth and latency.

---

## Objectives

1. Define the collective operation interface
2. Implement core collective algorithms (Ring, Tree, Hierarchical)
3. Support gradient compression techniques
4. Create a registry for custom collectives
5. Handle heterogeneous network topology

---

## Deliverables

### D7.1: Primitives Module Structure

```
distensor/
└── primitives/
    ├── __init__.py           # Public exports
    ├── base.py               # CollectiveOp base class
    ├── allreduce.py          # AllReduce implementations
    ├── allgather.py          # AllGather implementations
    ├── scatter.py            # Scatter implementations
    ├── reducescatter.py      # ReduceScatter implementations
    ├── broadcast.py          # Broadcast implementations
    ├── compression.py        # Gradient compression
    ├── topology.py           # Network topology handling
    └── registry.py           # Custom collective registration
```

### D7.2: Collective Operation Base (`base.py`)

**Abstract Base Class: `CollectiveOp`**

```
CollectiveOp:
    name: str                          # Unique identifier
    
    @abstractmethod
    execute(tensor, participants, topology) -> Tensor
    
    @abstractmethod
    estimate_time(tensor_size, participants, topology) -> float
    
    supports_compression: bool = False
    supports_async: bool = False
```

**Participant Abstraction:**
```
Participant:
    worker_id: str
    rank: int                          # Rank in this collective
    device: DeviceInfo                 # GPU type, memory
    connection: ConnectionInfo         # Latency, bandwidth to others
```

**Execution Context:**
```
CollectiveContext:
    participants: List[Participant]
    topology: NetworkTopology
    dtype: torch.dtype
    stream: Optional[torch.cuda.Stream]
```

### D7.3: AllReduce Implementations (`allreduce.py`)

**1. Ring AllReduce**
- Optimal for homogeneous bandwidth
- O(n) latency, O(1) bandwidth per node
- Implementation: chunk tensor, rotate reduce-scatter, then all-gather

**2. Tree AllReduce**
- Better for high-latency networks
- O(log n) latency
- Implementation: reduce to root, broadcast result

**3. Recursive Halving-Doubling**
- Good for power-of-2 participant counts
- Balanced latency/bandwidth tradeoff

**4. Hierarchical AllReduce**
- For mixed network topologies (inter-node vs intra-node)
- Local reduce first, then global reduce, then broadcast
- Critical for cross-region DP

**5. Butterfly AllReduce**
- Alternative to ring for specific topologies
- Good theoretical properties

**Algorithm Selection:**
```
select_allreduce_algorithm(tensor_size, topology, participants) -> AllReduceOp
```

Heuristics:
- Small tensors (<1MB): Direct/Tree
- Large tensors (>1MB): Ring
- Heterogeneous bandwidth: Hierarchical
- High latency: Tree or Butterfly

### D7.4: AllGather Implementations (`allgather.py`)

**Purpose:** Gather tensor shards from all participants

**Use Cases:**
- Collecting TP shards after parallel computation
- Gathering activations across PP stages

**Implementations:**
1. **Ring AllGather** - Rotate and concatenate
2. **Tree AllGather** - Gather to root, broadcast
3. **Direct AllGather** - All-to-all for small groups

### D7.5: Scatter Implementations (`scatter.py`)

**Purpose:** Distribute tensor chunks to participants

**Use Cases:**
- Distributing data to DP replicas
- Sharding tensors for TP

**Implementations:**
1. **Direct Scatter** - Point-to-point from root
2. **Tree Scatter** - Hierarchical distribution

### D7.6: ReduceScatter Implementations (`reducescatter.py`)

**Purpose:** Reduce and scatter in one operation

**Use Cases:**
- Gradient reduction with memory efficiency
- ZeRO optimizer state partitioning

**Implementations:**
1. **Ring ReduceScatter** - Combined with ring allreduce
2. **Direct ReduceScatter** - For small groups

### D7.7: Gradient Compression (`compression.py`)

**Compression Techniques:**

1. **TopK Sparsification**
   - Keep only top K% of gradients by magnitude
   - Error feedback for unselected gradients
   - Configurable K (typically 0.1-10%)

2. **Random Sparsification**
   - Randomly sample gradients
   - Unbiased estimator with error feedback

3. **Quantization**
   - Reduce precision (fp32 → fp16, int8)
   - QSGD: Quantized SGD with randomized rounding

4. **1-bit Adam**
   - Extreme compression for Adam
   - Momentum-based error compensation

**Compression Interface:**
```
Compressor:
    compress(tensor) -> CompressedTensor
    decompress(compressed) -> Tensor
    
CompressedAllReduce(AllReduceOp):
    compressor: Compressor
```

**Design Choice:**
- Compression is opt-in via config
- Error feedback maintained across steps
- Automatic fallback for compression failures

### D7.8: Network Topology (`topology.py`)

**NetworkTopology Class:**
- Represents connectivity between participants
- Stores measured bandwidth and latency
- Updates dynamically based on measurements

**Topology Discovery:**
- Bandwidth probing between workers
- Latency measurement
- Automatic topology detection (tree, mesh, hierarchical)

**Topology Representation:**
```
NetworkTopology:
    participants: List[str]
    bandwidth_matrix: np.ndarray       # Participant × Participant
    latency_matrix: np.ndarray         # Participant × Participant
    
    get_bandwidth(src, dst) -> float
    get_latency(src, dst) -> float
    get_optimal_tree() -> Tree
    get_ring_order() -> List[int]
```

### D7.9: Custom Collective Registry (`registry.py`)

**Registration API:**

```
@ds.register_collective("my_allreduce")
class MyAllReduce(AllReduceOp):
    def execute(self, tensor, participants, topology):
        # Custom implementation
        ...
    
    def estimate_time(self, tensor_size, participants, topology):
        ...
```

**Registry Functions:**
- `register_collective(name)(cls)` - Decorator
- `get_collective(name) -> CollectiveOp`
- `list_collectives() -> List[str]`

**Usage in Config:**
```
ParallelConfig(
    ...,
    allreduce_op="my_allreduce",  # Uses registered custom op
)
```

**Design Choice:**
- Custom collectives must extend base classes
- Must implement estimate_time for scheduler
- Deployed to workers via packages

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Technical User Assumption** | Expose algorithm selection, provide custom registration |
| **Layered Control** | Auto-selection with override capability |
| **Open Source** | Core algorithms open, extensible via registry |

---

## Dependencies

- **External:** torch, numpy
- **Internal:**
  - Plan 03 (comm for P2P transport)
  - Plan 02 (proto for wire format)

---

## Performance Considerations

**Overlapping Communication:**
- Support async execution
- Pipeline communication with computation
- Multiple streams for concurrent collectives

**Memory Efficiency:**
- In-place operations where possible
- Chunked operations for large tensors
- Temporary buffer reuse

**Bandwidth Optimization:**
- Measure actual bandwidth, not theoretical
- Adapt to network conditions
- Prefer local communication paths

---

## Testing Strategy

1. **Unit Tests:**
   - Correctness of each collective algorithm
   - Compression accuracy
   - Topology representation

2. **Integration Tests:**
   - Collective execution with mock network
   - Algorithm selection heuristics
   - Custom collective registration

3. **Performance Tests:**
   - Benchmark against NCCL (where applicable)
   - Scaling tests with increasing participants
   - Compression overhead measurement

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Run an AllReduce across multiple sandbox workers and validate correctness on a known tensor.
2. Add a network shaping scenario (increased latency or reduced bandwidth) and validate topology measurements/heuristics change as expected.
3. Fault scenario: kill one participant mid-collective and assert a clean failure signal and retryability semantics (full recovery behavior lands with Plan 17).

---

## Open Source Considerations

- Document all algorithms with references
- Benchmark suite for comparison
- Examples of custom collectives
- Integration guides for novel networks

---

## Success Criteria

1. All collective operations are correct
2. Algorithm selection makes reasonable choices
3. Compression reduces bandwidth with acceptable accuracy loss
4. Custom collectives can be registered and used
5. Performance within 2× of NCCL for comparable scenarios

