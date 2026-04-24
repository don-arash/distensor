"""Estimate FLOPs consumed per training step.

Thin wrapper around :func:`distensor.mesh.profiling.profile_model` that
applies the conventional forward+backward multiplier to the per-sample
FLOPs estimate and scales by batch size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from distensor.mesh.profiling import profile_model

if TYPE_CHECKING:
    from torch import nn

# Backward pass is ~2x a forward pass on standard autograd; include the
# forward itself and you land at 3x. Good enough for a "work done" number.
_BACKWARD_MULTIPLIER = 3


def flops_per_step(
    model: nn.Module,
    batch_size: int,
    *,
    include_backward: bool = True,
) -> int:
    """Return estimated FLOPs for one training step at the given batch size.

    Args:
        model: The model being trained (any ``torch.nn.Module``).
        batch_size: Global batch size per step (not micro-batch).
        include_backward: If True, multiplies by 3x to cover fwd + bwd.
            Set False if you only forward (e.g. inference-style eval).

    Returns:
        Estimated FLOPs as an integer, suitable for the ``flops_per_step``
        kwarg of :class:`distensor.training.CloudProgressCallback`.
    """
    profile = profile_model(model)
    per_sample = profile.estimated_flops_per_sample
    multiplier = _BACKWARD_MULTIPLIER if include_backward else 1
    return int(per_sample * batch_size * multiplier)
