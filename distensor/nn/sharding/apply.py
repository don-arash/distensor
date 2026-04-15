"""Canonical tensor parallel sharding helpers.

Shared by training-time sharding (ShardLoader) and weight loading.

Responsibilities:
- Slice tensors for a given TP rank with validation.
- Shard nn.Linear modules consistently (row/column semantics).
- Apply a TensorParallelSpec to a state_dict.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding.spec import Replicate, Shard, ShardingSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch


def _validate_divisible(value: int, divisor: int, *, context: str) -> None:
    if divisor <= 0:
        raise ConfigurationError(
            f"Divisor must be positive for {context}", {"value": value, "divisor": divisor}
        )
    if value % divisor != 0:
        raise ConfigurationError(
            f"{context}: {value} must be divisible by {divisor}",
            {"value": value, "divisor": divisor},
        )


def shard_tensor_for_tp_rank(
    tensor: torch.Tensor,
    *,
    shard_dim: int,
    tp_rank: int,
    tp_degree: int,
) -> torch.Tensor:
    """Return the TP shard of a tensor for a specific rank."""
    if shard_dim < 0 or shard_dim >= tensor.dim():
        raise ConfigurationError(
            "Invalid shard_dim for tensor",
            {"shard_dim": shard_dim, "ndim": tensor.dim()},
        )
    _validate_divisible(int(tensor.size(shard_dim)), tp_degree, context="TP sharding")
    chunks = tensor.chunk(tp_degree, dim=shard_dim)
    shard = chunks[tp_rank]
    # Avoid view-based shards to keep autograd happy.
    return shard.contiguous()


def apply_tp_spec_to_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    tp_spec: ShardingSpec,
    *,
    tp_rank: int,
    tp_degree: int,
) -> dict[str, torch.Tensor]:
    """Return a new state_dict with tensors sharded per TP rank."""
    result: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        spec = tp_spec.get_spec_for_param(name)
        if spec is None or isinstance(spec, Replicate):
            result[name] = tensor
            continue
        if isinstance(spec, Shard):
            shard = shard_tensor_for_tp_rank(
                tensor,
                shard_dim=spec.dim,
                tp_rank=tp_rank,
                tp_degree=tp_degree,
            )
            result[name] = shard
            continue
        raise ConfigurationError(
            f"Unsupported sharding spec type for {name}: {type(spec).__name__}",
            {"param": name, "spec_type": type(spec).__name__},
        )
    return result
