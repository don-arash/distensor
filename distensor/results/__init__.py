"""Results and attribution module for disTensor training outputs.

This module provides dataclasses for encapsulating training step outputs,
including loss values, gradient norms, timing breakdowns, and attribution
information. Attribution is critical for debugging distributed training -
every result traces back to which workers, stages, and data produced it.

Key components:

- **LossResult**: Aggregated training metrics with fail-fast validation
- **Attribution**: Provenance tracking for workers, stages, and data
- **Timing**: Execution timing breakdown (forward, backward, communication)
- **Diagnostics**: Deep debugging utilities (expensive, opt-in)

Example:
    Basic usage with forward-backward results:

    >>> result = model.forward_backward(batch)
    >>> result.raise_if_bad()  # Fail fast on NaN/Inf
    >>> print(f"Loss: {result.loss:.4f}, Grad norm: {result.gradient_norm:.4f}")

    Debugging slow steps:

    >>> bottleneck = result.attribution.get_bottleneck_stage()
    >>> print(f"Bottleneck stage: {bottleneck}")
    >>> print(f"Stage balance: {result.attribution.get_stage_balance():.2%}")
"""

from distensor.results.attribution import Attribution
from distensor.results.diagnostics import (
    Diagnostics,
    Histogram,
    MemorySnapshot,
    TensorStats,
)
from distensor.results.loss_result import LossResult
from distensor.results.timing import StageTiming, Timing

__all__ = [
    "Attribution",
    "Diagnostics",
    "Histogram",
    "LossResult",
    "MemorySnapshot",
    "StageTiming",
    "TensorStats",
    "Timing",
]
