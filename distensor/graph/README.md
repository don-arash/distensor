# Graph Analysis Module

This module provides the core intelligence for `distensor`'s distributed training capabilities. It handles PyTorch FX-based model tracing, resource estimation, graph analysis, and sharding validation.

## Overview

The graph module acts as the bridge between user code (PyTorch models) and the distributed execution engine. It transforms a standard `nn.Module` into an analyzed, sharded, and validated execution plan.

```
distensor/graph/
├── types.py          # Internal domain dataclasses (StageDefinition, PartitionPlan)
├── node.py           # Node classification (NodeCategory, NodeInfo)
├── tracer.py         # FX tracing with strict mode and shape propagation
├── estimator.py      # FLOPs and memory estimation logic (single source of truth)
├── analyzer.py       # GraphAnalyzer: The main entry point for analysis
├── validator.py      # Validates sharding configs against the traced graph
└── serialization.py  # Protobuf converters for saving/loading plans
```

> **Note:** `estimator.py` is the single source of truth for all low-level estimation helpers (dtype bytes, linear/attention/conv FLOPs). Other modules like `distensor.mesh.profiling` import from here to avoid duplication.

## Key Design Decisions

### 1. Strict FX Tracing
**Decision:** We enforce strict PyTorch FX traceability.
**Why:** To guarantee correctness in distributed execution, we must know the exact data dependencies and operations. We do not support "opaque" nodes or dynamic control flow that depends on tensor data (e.g., `if tensor.sum() > 0:`).
**Production Implication:** Users must write models that are symbolically traceable. Dynamic behavior must be expressed via control flow that resolves at trace time (e.g., based on config) or typically avoided in the model forward pass.

### 2. Separation of Intent vs. Execution
**Decision:** We distinguish between the user's *sharding intent* and the system's *internal representation*.
*   **User Intent:** `distensor.nn.sharding.StageMapping` (User-friendly, high-level).
*   **Internal Representation:** `distensor.graph.types.StageMapping` and `StageDefinition` (Precise, contains analysis data like FLOPs/memory).
**Why:** This allows users to provide simple configs ("put layer X on stage 0") while the system enriches this with heavy analysis data for the runtime.

### 3. Offline Planning & Validation
**Decision:** Graph analysis and validation happen *before* any distributed resources are allocated.
**Why:** To fail fast. We catch invalid sharding (e.g., sharding a non-existent dimension, or a cycle in the pipeline) immediately.
**Production Implication:** The "Coordinator" node can plan the entire execution without needing to spin up a GPU cluster.

### 4. Immutable Types
**Decision:** All graph and plan dataclasses are frozen/immutable.
**Why:** Distributed systems are complex; mutable state leads to subtle race conditions and bugs. Once a plan is generated, it is rock-solid.

## Downstream Usage

This module is the "brain" used by several other components:

*   **`distensor.nn` (DistributedModel)**: Uses `GraphAnalyzer` to validate the user's `StageMapping` and generate the final `PartitionPlan`.
*   **`distensor.mesh` (Feasibility)**: Consumes the analyzed graph (specifically FLOPs and memory estimates) to determine if a model fits on a given physical device mesh.
*   **`distensor.node` (Execution)**: The worker nodes receive the `PartitionPlan` (serialized via `serialization.py`) to know which parts of the model to execute and how to communicate.

## Adding Support for New Architectures

### Adding New Node Categories

When new layer types appear (e.g., a novel attention variant), update `node.py`:

```python
# 1. Add to NodeCategory enum if it's a new category
class NodeCategory(Enum):
    ...
    MIXTURE_OF_EXPERTS = "moe"  # New category

# 2. Add patterns for classification
_CATEGORY_PATTERNS[NodeCategory.MIXTURE_OF_EXPERTS] = (
    "moe", "mixture", "expert", "router",
)

# 3. Add module type mapping for call_module nodes
_MODULE_TYPE_CATEGORIES[nn.MoELayer] = NodeCategory.MIXTURE_OF_EXPERTS
```

### Adding FLOP Estimation for New Operations

Update `estimator.py`:

```python
def estimate_moe_flops(
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    num_experts: int,
    top_k: int,
) -> int:
    """Estimate FLOPs for Mixture-of-Experts layer."""
    # Router: batch * seq * hidden * num_experts
    router_flops = batch_size * seq_len * hidden_dim * num_experts
    # Selected experts: top_k * (expert FFN flops)
    expert_flops = top_k * estimate_linear_flops(hidden_dim, hidden_dim * 4, batch_size, seq_len)
    return router_flops + expert_flops
```

Then update `estimate_node_resources()` to use this function when detecting MoE operations.

---

## Adding New Gather Modes

Gather modes define how sharded tensors are communicated during tensor parallelism. Here's how to add a new mode:

### Step 1: Update `types.py`

Add the new mode to the `GatherMode` enum:

```python
class GatherMode(Enum):
    UNSPECIFIED = "unspecified"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_REDUCE = "all_reduce"
    # New modes:
    RING_EXCHANGE = "ring_exchange"      # For sequence parallelism
    ASYNC_ALL_GATHER = "async_all_gather" # Overlapped communication
```

### Step 2: Update `serialization.py`

Add mappings to/from proto enum values:

```python
_GATHER_MODE_TO_PROTO = {
    ...
    GatherMode.RING_EXCHANGE: 4,      # Match proto enum value
    GatherMode.ASYNC_ALL_GATHER: 5,
}

_PROTO_TO_GATHER_MODE = {v: k for k, v in _GATHER_MODE_TO_PROTO.items()}
```

### Step 3: Update `config.proto`

Add the new enum values in `distensor/proto/config.proto`:

```protobuf
enum GatherMode {
  GATHER_MODE_UNSPECIFIED = 0;
  GATHER_MODE_ALL_GATHER = 1;
  GATHER_MODE_REDUCE_SCATTER = 2;
  GATHER_MODE_ALL_REDUCE = 3;
  GATHER_MODE_RING_EXCHANGE = 4;      // New
  GATHER_MODE_ASYNC_ALL_GATHER = 5;   // New
}
```

Then regenerate proto files:

```bash
make proto
```

### Step 4: Update Validation (if needed)

If the new gather mode has constraints, update `validator.py`:

```python
def validate_tensor_spec(...) -> list[ValidationError]:
    ...
    # Example: RING_EXCHANGE only valid for sequence dimension
    if shard_spec.gather_mode == GatherMode.RING_EXCHANGE:
        if shard_spec.shard_dim != ShardDimension.SEQUENCE:
            errors.append(ValidationError(
                message="RING_EXCHANGE only valid for sequence dimension sharding",
                location=shard_spec.layer_name,
            ))
```

### Propagation Path

When you add a new `GatherMode`, changes propagate through:

```
types.py (GatherMode enum)
    ↓
serialization.py (proto mapping)
    ↓
config.proto (protobuf enum)
    ↓
[Downstream consumers:]
    - distensor/nn/distributed_model.py
    - distensor/primitives/collectives.py
```

---

## Adding New Shard Dimensions

Similarly for `ShardDimension`:

### Step 1: Update `types.py`

```python
class ShardDimension(Enum):
    UNSPECIFIED = "unspecified"
    ROW = "row"
    COLUMN = "column"
    NONE = "none"
    # New:
    SEQUENCE = "sequence"  # For sequence parallelism
    BATCH = "batch"        # Explicit batch dimension sharding
```

### Step 2: Update `serialization.py`

```python
_SHARD_DIM_TO_PROTO = {
    ...
    ShardDimension.SEQUENCE: 4,
    ShardDimension.BATCH: 5,
}
```

### Step 3: Update `config.proto`

```protobuf
enum ShardDimension {
  SHARD_DIMENSION_UNSPECIFIED = 0;
  SHARD_DIMENSION_ROW = 1;
  SHARD_DIMENSION_COLUMN = 2;
  SHARD_DIMENSION_NONE = 3;
  SHARD_DIMENSION_SEQUENCE = 4;  // New
  SHARD_DIMENSION_BATCH = 5;     // New
}
```

### Step 4: Update Validation

In `validator.py`, update dimension index mapping:

```python
if shard_spec.shard_dim == ShardDimension.SEQUENCE:
    dim_idx = -2  # Typically second-to-last dimension
elif shard_spec.shard_dim == ShardDimension.BATCH:
    dim_idx = 0   # First dimension
```

---

## Testing New Additions

When adding new categories, modes, or dimensions:

1.  **Unit tests**: Add to `tests/graph/test_types.py` for enum values
2.  **Serialization tests**: Add round-trip tests in `tests/graph/test_serialization.py`
3.  **Classification tests**: If adding node categories, add tests in `tests/graph/test_node.py`
4.  **Validation tests**: Add edge case tests in `tests/graph/test_validator.py`

Example test for a new gather mode:

```python
def test_ring_exchange_roundtrip(self) -> None:
    original = TensorShardSpec(
        layer_name="test",
        param_name="weight",
        shard_dim=ShardDimension.SEQUENCE,
        num_shards=4,
        gather_mode=GatherMode.RING_EXCHANGE,
    )
    proto = tensor_shard_spec_to_proto(original)
    restored = tensor_shard_spec_from_proto(proto)
    self.assertEqual(restored.gather_mode, GatherMode.RING_EXCHANGE)
```

## Module Dependencies

```
graph/types.py          ← No dependencies (pure dataclasses)
graph/node.py           ← torch.nn (for module type detection)
graph/tracer.py         ← torch.fx, core.exceptions
graph/estimator.py      ← torch (for dtype)
graph/analyzer.py       ← tracer, node, estimator
graph/validator.py      ← types, analyzer
graph/serialization.py  ← types, proto.config_pb2
```

When modifying types, ensure serialization stays in sync with proto definitions.
