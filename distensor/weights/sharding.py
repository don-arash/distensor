"""Tensor sharding logic for distributed weight loading.

Provides utilities for computing tensor parallel shards and model-specific
sharding rules for common architectures (LLaMA, Mistral, GPT-2, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


class ShardDim(Enum):
    """Dimension along which to shard a tensor.

    ROW: Shard along dimension 0 (output dimension for Linear)
    COLUMN: Shard along dimension 1 (input dimension for Linear)
    REPLICATE: Don't shard, replicate across workers
    """

    ROW = 0
    COLUMN = 1
    REPLICATE = -1


@dataclass(frozen=True)
class ShardSpec:
    """Specification for how to shard a tensor.

    Attributes:
        dim: Dimension to shard along, or REPLICATE for no sharding
        contiguous: Whether shards should be contiguous in memory
    """

    dim: ShardDim
    contiguous: bool = True

    @classmethod
    def row(cls, contiguous: bool = True) -> ShardSpec:
        """Create a row-parallel shard spec (dim=0).

        Used for: q_proj, k_proj, v_proj, gate_proj, up_proj weights.
        """
        return cls(dim=ShardDim.ROW, contiguous=contiguous)

    @classmethod
    def column(cls, contiguous: bool = True) -> ShardSpec:
        """Create a column-parallel shard spec (dim=1).

        Used for: o_proj, down_proj weights.
        """
        return cls(dim=ShardDim.COLUMN, contiguous=contiguous)

    @classmethod
    def replicate(cls) -> ShardSpec:
        """Create a replicate spec (no sharding).

        Used for: LayerNorm, embeddings, biases.
        """
        return cls(dim=ShardDim.REPLICATE)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "dim": self.dim.name,
            "contiguous": self.contiguous,
        }


# Pre-defined sharding rules for common model architectures
# Maps layer name patterns to ShardSpec
MODEL_SHARD_RULES: dict[str, dict[str, ShardSpec]] = {
    "llama": {
        # Attention projections
        r".*\.self_attn\.q_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.k_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.v_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.o_proj\.weight$": ShardSpec.column(),
        # MLP projections
        r".*\.mlp\.gate_proj\.weight$": ShardSpec.row(),
        r".*\.mlp\.up_proj\.weight$": ShardSpec.row(),
        r".*\.mlp\.down_proj\.weight$": ShardSpec.column(),
        # LayerNorm - replicated
        r".*\.input_layernorm\.weight$": ShardSpec.replicate(),
        r".*\.post_attention_layernorm\.weight$": ShardSpec.replicate(),
        # Embeddings - replicated (vocabulary parallel is separate)
        r".*embed_tokens\.weight$": ShardSpec.replicate(),
        # LM head - row parallel for output
        r".*lm_head\.weight$": ShardSpec.row(),
        # Final norm
        r".*\.norm\.weight$": ShardSpec.replicate(),
    },
    "mistral": {
        # Same as LLaMA architecture
        r".*\.self_attn\.q_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.k_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.v_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.o_proj\.weight$": ShardSpec.column(),
        r".*\.mlp\.gate_proj\.weight$": ShardSpec.row(),
        r".*\.mlp\.up_proj\.weight$": ShardSpec.row(),
        r".*\.mlp\.down_proj\.weight$": ShardSpec.column(),
        r".*\.input_layernorm\.weight$": ShardSpec.replicate(),
        r".*\.post_attention_layernorm\.weight$": ShardSpec.replicate(),
        r".*embed_tokens\.weight$": ShardSpec.replicate(),
        r".*lm_head\.weight$": ShardSpec.row(),
        r".*\.norm\.weight$": ShardSpec.replicate(),
    },
    "gpt2": {
        # Attention (combined QKV)
        r".*\.attn\.c_attn\.weight$": ShardSpec.row(),
        r".*\.attn\.c_proj\.weight$": ShardSpec.column(),
        # MLP
        r".*\.mlp\.c_fc\.weight$": ShardSpec.row(),
        r".*\.mlp\.c_proj\.weight$": ShardSpec.column(),
        # LayerNorm - replicated
        r".*\.ln_\d+\.weight$": ShardSpec.replicate(),
        r".*\.ln_f\.weight$": ShardSpec.replicate(),
        # Embeddings
        r".*wte\.weight$": ShardSpec.replicate(),
        r".*wpe\.weight$": ShardSpec.replicate(),
        # Biases - always replicated
        r".*\.bias$": ShardSpec.replicate(),
    },
    "falcon": {
        # Attention
        r".*\.self_attention\.query_key_value\.weight$": ShardSpec.row(),
        r".*\.self_attention\.dense\.weight$": ShardSpec.column(),
        # MLP
        r".*\.mlp\.dense_h_to_4h\.weight$": ShardSpec.row(),
        r".*\.mlp\.dense_4h_to_h\.weight$": ShardSpec.column(),
        # LayerNorm
        r".*\.input_layernorm\.weight$": ShardSpec.replicate(),
        r".*\.ln_attn\.weight$": ShardSpec.replicate(),
        r".*\.ln_mlp\.weight$": ShardSpec.replicate(),
        # Embeddings
        r".*word_embeddings\.weight$": ShardSpec.replicate(),
        r".*lm_head\.weight$": ShardSpec.row(),
    },
    "phi": {
        # Phi-2 / Phi-3 style
        r".*\.self_attn\.q_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.k_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.v_proj\.weight$": ShardSpec.row(),
        r".*\.self_attn\.dense\.weight$": ShardSpec.column(),
        r".*\.mlp\.fc1\.weight$": ShardSpec.row(),
        r".*\.mlp\.fc2\.weight$": ShardSpec.column(),
        r".*\.input_layernorm\.weight$": ShardSpec.replicate(),
        r".*embed_tokens\.weight$": ShardSpec.replicate(),
        r".*lm_head\.weight$": ShardSpec.row(),
    },
}


def get_shard_spec(model_type: str, layer_name: str) -> ShardSpec:
    """Get sharding specification for a layer.

    Args:
        model_type: Model architecture type (e.g., "llama", "gpt2")
        layer_name: Full layer name including path (e.g., "layers.0.self_attn.q_proj.weight")

    Returns:
        ShardSpec for the layer

    Raises:
        ValueError: If model_type is unknown or layer doesn't match any rule
    """
    model_type = model_type.lower()
    if model_type not in MODEL_SHARD_RULES:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported: {list(MODEL_SHARD_RULES.keys())}"
        )

    rules = MODEL_SHARD_RULES[model_type]
    for pattern, spec in rules.items():
        if re.match(pattern, layer_name):
            return spec

    # Default to replicate for unmatched layers
    return ShardSpec.replicate()


def compute_tp_shards(
    tensor: torch.Tensor,
    dim: int,
    tp_degree: int,
) -> list[torch.Tensor]:
    """Compute tensor parallel shards from a full tensor.

    Splits a tensor along the specified dimension into tp_degree equal parts.

    Args:
        tensor: Full tensor to shard
        dim: Dimension to split along (0 for row, 1 for column)
        tp_degree: Number of shards (tensor parallel degree)

    Returns:
        List of tensor shards

    Raises:
        ValueError: If tensor dimension is not divisible by tp_degree
    """
    if dim < 0 or dim >= tensor.dim():
        raise ValueError(f"Invalid dim {dim} for tensor with {tensor.dim()} dimensions")

    size = tensor.size(dim)
    if size % tp_degree != 0:
        raise ValueError(
            f"Dimension {dim} size {size} not divisible by tp_degree {tp_degree}"
        )

    return list(tensor.chunk(tp_degree, dim=dim))


def get_shard_for_rank(
    tensor: torch.Tensor,
    spec: ShardSpec,
    tp_rank: int,
    tp_degree: int,
) -> torch.Tensor:
    """Get the shard of a tensor for a specific TP rank.

    Args:
        tensor: Full tensor
        spec: Sharding specification
        tp_rank: Tensor parallel rank
        tp_degree: Tensor parallel degree

    Returns:
        Tensor shard for the given rank

    Raises:
        ValueError: If tensor cannot be sharded as specified
    """
    if spec.dim == ShardDim.REPLICATE:
        return tensor

    dim = spec.dim.value
    shards = compute_tp_shards(tensor, dim, tp_degree)
    shard = shards[tp_rank]

    if spec.contiguous:
        shard = shard.contiguous()

    return shard


def compute_shard_size(
    full_shape: tuple[int, ...],
    spec: ShardSpec,
    tp_degree: int,
) -> tuple[int, ...]:
    """Compute the shape of a shard given full shape and spec.

    Args:
        full_shape: Shape of the full tensor
        spec: Sharding specification
        tp_degree: Tensor parallel degree

    Returns:
        Shape of each shard
    """
    if spec.dim == ShardDim.REPLICATE:
        return full_shape

    dim = spec.dim.value
    if dim >= len(full_shape):
        return full_shape

    shard_shape = list(full_shape)
    shard_shape[dim] = full_shape[dim] // tp_degree
    return tuple(shard_shape)


def validate_shardable(
    tensor_shape: tuple[int, ...],
    spec: ShardSpec,
    tp_degree: int,
) -> list[str]:
    """Validate that a tensor can be sharded with the given spec.

    Args:
        tensor_shape: Shape of the tensor
        spec: Sharding specification
        tp_degree: Tensor parallel degree

    Returns:
        List of error messages (empty if valid)
    """
    errors = []

    if spec.dim == ShardDim.REPLICATE:
        return errors

    dim = spec.dim.value
    if dim >= len(tensor_shape):
        errors.append(
            f"Shard dimension {dim} exceeds tensor rank {len(tensor_shape)}"
        )
        return errors

    if tensor_shape[dim] % tp_degree != 0:
        errors.append(
            f"Dimension {dim} size {tensor_shape[dim]} not divisible by tp_degree {tp_degree}"
        )

    return errors


def get_layer_pp_assignment(
    layer_name: str,
    num_layers: int,
    pp_degree: int,
) -> int:
    """Determine which pipeline stage a layer belongs to.

    Assumes uniform distribution of layers across stages.

    Args:
        layer_name: Layer name (e.g., "layers.15.self_attn.q_proj")
        num_layers: Total number of transformer layers
        pp_degree: Pipeline parallel degree

    Returns:
        Pipeline stage index (0 to pp_degree-1)
    """
    # Extract layer index from name
    match = re.search(r"layers?\.(\d+)\.", layer_name)
    if not match:
        # Non-layer parameters (embeddings, final norm) go to first/last stage
        if "embed" in layer_name.lower():
            return 0
        if "lm_head" in layer_name.lower() or "norm" in layer_name.lower():
            return pp_degree - 1
        return 0

    layer_idx = int(match.group(1))
    layers_per_stage = num_layers // pp_degree
    stage = min(layer_idx // layers_per_stage, pp_degree - 1)
    return stage


def get_layers_for_stage(
    num_layers: int,
    pp_degree: int,
    pp_rank: int,
) -> tuple[int, int]:
    """Get the layer range for a pipeline stage.

    Args:
        num_layers: Total number of transformer layers
        pp_degree: Pipeline parallel degree
        pp_rank: Pipeline stage index

    Returns:
        Tuple of (start_layer, end_layer) exclusive range
    """
    layers_per_stage = num_layers // pp_degree
    remainder = num_layers % pp_degree

    # Distribute remainder layers to first stages
    if pp_rank < remainder:
        start = pp_rank * (layers_per_stage + 1)
        end = start + layers_per_stage + 1
    else:
        start = pp_rank * layers_per_stage + remainder
        end = start + layers_per_stage

    return start, end


def filter_layers_for_rank(
    layer_names: list[str],
    num_layers: int,
    pp_degree: int,
    pp_rank: int,
) -> list[str]:
    """Filter layer names to only those belonging to a PP rank.

    Args:
        layer_names: All layer names
        num_layers: Total number of transformer layers
        pp_degree: Pipeline parallel degree
        pp_rank: Pipeline stage index

    Returns:
        List of layer names assigned to this rank
    """
    start, end = get_layers_for_stage(num_layers, pp_degree, pp_rank)
    result = []

    for name in layer_names:
        match = re.search(r"layers?\.(\d+)\.", name)
        if match:
            layer_idx = int(match.group(1))
            if start <= layer_idx < end:
                result.append(name)
        else:
            # Embeddings go to first stage
            if ("embed" in name.lower() and pp_rank == 0) or (("lm_head" in name.lower() or name.endswith(".norm.weight")) and pp_rank == pp_degree - 1):
                result.append(name)

    return result

