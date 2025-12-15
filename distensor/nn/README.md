# distensor.nn - Distributed Neural Network Module

This module provides the core abstractions for distributed training with explicit 4D parallelism control.

## Overview

The `nn` module wraps PyTorch models for distributed execution. **Users must provide sharding configuration** - the system validates and executes it, but does not auto-generate sharding.

```python
import torch
import torch.nn as nn
import distensor as ds
from distensor.nn import DistributedModel, StageMapping, TensorParallelSpec, Shard, Replicate

# Your PyTorch model (must be FX-traceable)
model = MyTransformerModel()  # or any nn.Module

# Define how model is partitioned across pipeline stages
mapping = StageMapping.from_dict({
    0: ["embed_tokens", "layers.0:8"],
    1: ["layers.8:16"],
    2: ["layers.16:24"],
    3: ["layers.24:32", "lm_head"],
})

# Define tensor parallel sharding (required when TP > 1)
tp_spec = TensorParallelSpec({
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),
    "layers.*.input_layernorm.weight": Replicate(),
})

# Create distributed model
config = ds.ParallelConfig(pipeline_parallel=4, tensor_parallel=2, data_parallel=8)
dist_model = DistributedModel(model, config, mapping, tp_spec)

# Use in training loop
batch = torch.randn(32, 512)  # your input data
labels = torch.randint(0, 1000, (32,))  # your labels
result = dist_model.forward_backward(batch, labels)
print(f"Loss: {result.loss}")
```

## Key Components

| Component | Purpose |
|-----------|---------|
| `DistributedModel` | Main wrapper for PyTorch models |
| `StageMapping` | Pipeline stage boundaries (PP) |
| `TensorParallelSpec` | Tensor sharding specs (TP) |
| `PartitionPlan` | Validated execution plan |
| `Analysis` | Memory/compute analysis |

## Module Structure

```
nn/
├── __init__.py              # Public exports
├── distributed_model.py     # DistributedModel wrapper
├── partition_plan.py        # PartitionPlan with visualization
├── analysis.py              # Model analysis
├── large_model.py           # Meta device support
└── sharding/
    ├── stage_mapping.py     # StageMapping
    └── tensor_spec.py       # Shard, Replicate, TensorParallelSpec
```

## Extending Support for New torch.nn Modules

When adding support for new `torch.nn` module types, you need to update:

1. **Node classification** (`distensor/graph/node.py`)
2. **Resource estimation** (`distensor/graph/estimator.py`)
3. **Tests** (`tests/graph/` and `tests/nn/`)

### Example: Adding Support for `nn.MultiheadAttention`

#### Step 1: Update Node Classification

In `distensor/graph/node.py`, add the module type to `_init_module_categories`:

```python
def _init_module_categories() -> None:
    global _MODULE_TYPE_CATEGORIES
    _MODULE_TYPE_CATEGORIES = {
        # ... existing entries ...
        nn.MultiheadAttention: NodeCategory.ATTENTION,  # ADD THIS
    }
```

#### Step 2: Add FLOPs Estimation

In `distensor/graph/estimator.py`, add or update estimation functions:

```python
def estimate_multihead_attention_flops(
    batch_size: int,
    seq_len: int,
    embed_dim: int,
    num_heads: int,
) -> int:
    """Estimate FLOPs for MultiheadAttention.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        
    Returns:
        Estimated FLOPs
    """
    # Q, K, V projections: 3 * 2 * batch * seq * embed * embed
    qkv_flops = 6 * batch_size * seq_len * embed_dim * embed_dim
    
    # Attention scores: 2 * batch * heads * seq * seq * head_dim
    head_dim = embed_dim // num_heads
    attn_flops = 2 * batch_size * num_heads * seq_len * seq_len * head_dim
    
    # Output projection: 2 * batch * seq * embed * embed
    out_flops = 2 * batch_size * seq_len * embed_dim * embed_dim
    
    return qkv_flops + 2 * attn_flops + out_flops
```

Then update `estimate_node_resources` to use it:

```python
def estimate_node_resources(node, shapes, dtype=torch.float32):
    # ... existing code ...
    
    elif "multihead" in target_str or "attention" in target_str:
        if output_shape:
            batch_seq = output_shape[0] * output_shape[1] if len(output_shape) > 1 else 1
            embed_dim = output_shape[-1] if output_shape else 0
            flops = estimate_multihead_attention_flops(
                batch_size=1, seq_len=batch_seq, embed_dim=embed_dim, num_heads=8
            )
    
    # ... rest of function ...
```

#### Step 3: Add Tests

Create tests for the new module type:

```python
# tests/graph/test_estimator.py

class MultiheadAttentionEstimationTest(absltest.TestCase):
    def test_estimate_multihead_attention_flops(self) -> None:
        flops = estimate_multihead_attention_flops(
            batch_size=2,
            seq_len=512,
            embed_dim=768,
            num_heads=12,
        )
        self.assertGreater(flops, 0)
        # Verify order of magnitude is reasonable
        # MHA should be O(batch * seq^2 * embed)
        expected_order = 2 * 512 * 512 * 768
        self.assertGreater(flops, expected_order)
```

### Adding New Sharding Patterns

For custom layers that need special TP sharding, extend `TensorParallelSpec`:

```python
# Example: Custom mixture-of-experts layer
tp_spec = TensorParallelSpec({
    # Standard attention sharding
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),
    
    # MoE expert sharding - shard experts across TP dimension
    "layers.*.moe.experts.*.w1.weight": Shard(dim=0),
    "layers.*.moe.experts.*.w2.weight": Shard(dim=1),
    
    # Router is replicated (small)
    "layers.*.moe.router.weight": Replicate(),
})
```

## Design Principles

1. **User-defined sharding**: Users know their models best - system validates, doesn't guess
2. **Explicit control**: No magic auto-sharding; user sees exactly what happens
3. **Traceable models required**: Models must be `torch.fx.symbolic_trace` compatible
4. **Layered validation**: Clear errors guide users to fix issues

## Testing

Run nn module tests:

```bash
uv run python -m unittest discover -s tests/nn -p 'test_*.py' -v
```

## See Also

- [Plan 06: Distributed Model](../../plan/06_distributed_model.md) - Full design spec
- [Graph Module README](../graph/README.md) - FX tracing and analysis

