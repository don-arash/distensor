"""Gradient clipping utilities for distributed training.

Provides gradient clipping methods that work correctly across distributed
workers, computing global norms when needed.
"""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003 - used at runtime in signatures
from enum import Enum

import torch
import torch.nn as nn

from distensor.primitives import CollectiveContext, ReduceOp, create_allreduce


class ClipType(str, Enum):
    """Gradient clipping methods."""

    NORM = "norm"
    VALUE = "value"


def compute_grad_norm(
    parameters: Iterator[nn.Parameter],
    norm_type: float = 2.0,
) -> torch.Tensor:
    """Compute the gradient norm of parameters.

    Args:
        parameters: Iterator over model parameters
        norm_type: Type of norm (default: L2)

    Returns:
        Gradient norm as a scalar tensor
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)

    device = grads[0].device
    dtype = grads[0].dtype

    if norm_type == float("inf"):
        total_norm = max(g.abs().max() for g in grads)
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(g, norm_type) for g in grads]),
            norm_type,
        )

    return total_norm.to(device=device, dtype=dtype)


def compute_global_grad_norm(
    parameters: Iterator[nn.Parameter],
    context: CollectiveContext | None,
    norm_type: float = 2.0,
) -> torch.Tensor:
    """Compute global gradient norm across all DP replicas.

    When context is provided (distributed mode), computes the global norm
    by AllReducing the local squared norms.

    Args:
        parameters: Iterator over model parameters
        context: Collective context for DP group (None for local mode)
        norm_type: Type of norm (default: L2)

    Returns:
        Global gradient norm as a scalar tensor
    """
    local_norm = compute_grad_norm(parameters, norm_type)

    if context is None or context.world_size <= 1:
        return local_norm

    # For global norm: sum local squared norms, then sqrt
    if norm_type == float("inf"):
        # For inf norm: take max across all workers
        allreduce = create_allreduce("direct", reduce_op=ReduceOp.MAX)
        return allreduce.execute(local_norm.unsqueeze(0), context).squeeze()

    # For p-norm: sum(local_norm^p) across workers, then take p-th root
    local_norm_p = local_norm.pow(norm_type)
    allreduce = create_allreduce("ring", reduce_op=ReduceOp.SUM)
    global_norm_p = allreduce.execute(local_norm_p.unsqueeze(0), context).squeeze()
    return global_norm_p.pow(1.0 / norm_type)


def clip_grad_norm(
    parameters: Iterator[nn.Parameter],
    max_norm: float,
    norm_type: float = 2.0,
    context: CollectiveContext | None = None,
) -> torch.Tensor:
    """Clip gradient norm to max_norm.

    Similar to torch.nn.utils.clip_grad_norm_ but works with distributed
    training by computing global norms across DP replicas.

    Args:
        parameters: Iterator over model parameters
        max_norm: Maximum allowed norm
        norm_type: Type of norm (default: L2)
        context: Collective context for DP group (None for local mode)

    Returns:
        The total (global) gradient norm before clipping
    """
    parameters = list(parameters)  # Materialize for multiple iterations
    total_norm = compute_global_grad_norm(iter(parameters), context, norm_type)

    if max_norm > 0:
        clip_coef = max_norm / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(clip_coef_clamped)

    return total_norm


def clip_grad_value(
    parameters: Iterator[nn.Parameter],
    clip_value: float,
) -> None:
    """Clip gradient values to [-clip_value, clip_value].

    Simple per-element clipping, no communication needed.

    Args:
        parameters: Iterator over model parameters
        clip_value: Maximum absolute gradient value
    """
    for p in parameters:
        if p.grad is not None:
            p.grad.clamp_(-clip_value, clip_value)


def check_grad_health(
    parameters: Iterator[nn.Parameter],
) -> tuple[bool, dict[str, int]]:
    """Check gradients for NaN/Inf values.

    Args:
        parameters: Iterator over model parameters

    Returns:
        Tuple of (is_healthy, stats) where stats contains counts of
        nan_count, inf_count, and total_params
    """
    nan_count = 0
    inf_count = 0
    total_params = 0

    for p in parameters:
        if p.grad is not None:
            total_params += 1
            if torch.isnan(p.grad).any():
                nan_count += 1
            if torch.isinf(p.grad).any():
                inf_count += 1

    is_healthy = nan_count == 0 and inf_count == 0
    stats = {
        "nan_count": nan_count,
        "inf_count": inf_count,
        "total_params": total_params,
    }
    return is_healthy, stats

