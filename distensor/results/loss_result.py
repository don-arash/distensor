"""LossResult dataclass for training step outputs.

This module provides the LossResult dataclass that encapsulates all
outputs from a distributed training step, including loss, gradient norm,
timing, and attribution for debugging.

Example:
    Using LossResult with fail-fast validation:

    >>> result = model.forward_backward(batch)
    >>> result.raise_if_bad()  # Raises TrainingError on NaN/Inf
    >>> print(f"Step {result.step}: loss={result.loss:.4f}")

    Checking validity without raising:

    >>> if not result.is_valid():
    ...     logger.warning("Bad values detected in result")
"""

import math
from dataclasses import dataclass, field
from typing import Any

from distensor.core.exceptions import TrainingError
from distensor.results.attribution import Attribution
from distensor.results.timing import Timing


def _is_bad(value: float) -> bool:
    """Check if a float value is NaN or Inf."""
    return math.isnan(value) or math.isinf(value)


@dataclass(frozen=True)
class LossResult:
    """Result of a forward-backward training step.

    Encapsulates all outputs from a distributed training step including
    the aggregated loss, gradient norm, per micro-batch losses, attribution
    for debugging, and detailed timing breakdown.

    Attributes:
        loss: Aggregated scalar loss (mean of micro-batch losses across DP replicas).
        gradient_norm: Global gradient norm before clipping.
        micro_batch_losses: Per micro-batch loss values for debugging.
        attribution: Provenance information (workers, stages, data).
        timing: Execution timing breakdown.
        step: Training step number.
    """

    loss: float
    gradient_norm: float
    step: int = 0
    micro_batch_losses: tuple[float, ...] = field(default_factory=tuple)
    attribution: Attribution = field(default_factory=Attribution)
    timing: Timing = field(default_factory=Timing)

    def is_valid(self) -> bool:
        """Check if all values are valid (no NaN or Inf).

        Returns:
            True if all values are valid, False otherwise.
        """
        if _is_bad(self.loss) or _is_bad(self.gradient_norm):
            return False
        return not any(_is_bad(mb_loss) for mb_loss in self.micro_batch_losses)

    def raise_if_bad(self) -> None:
        """Raise TrainingError if any values are NaN or Inf.

        This implements fail-fast semantics for distributed training.
        Call this after each step to catch numerical issues immediately.

        Raises:
            TrainingError: If loss, gradient_norm, or any micro_batch_loss
                contains NaN or Inf values.
        """
        bad_values: list[str] = []

        if _is_bad(self.loss):
            bad_values.append(f"loss={self.loss}")

        if _is_bad(self.gradient_norm):
            bad_values.append(f"gradient_norm={self.gradient_norm}")

        bad_mb_indices = [i for i, mb in enumerate(self.micro_batch_losses) if _is_bad(mb)]
        if bad_mb_indices:
            bad_values.append(f"micro_batch_losses at indices {bad_mb_indices}")

        if bad_values:
            raise TrainingError(
                f"Bad values detected at step {self.step}: {', '.join(bad_values)}",
                details={
                    "step": self.step,
                    "loss": self.loss,
                    "gradient_norm": self.gradient_norm,
                    "bad_micro_batch_indices": bad_mb_indices,
                    "workers": list(self.attribution.get_all_workers()),
                    "bottleneck_stage": self.attribution.get_bottleneck_stage(),
                },
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "loss": self.loss,
            "gradient_norm": self.gradient_norm,
            "step": self.step,
            "micro_batch_losses": list(self.micro_batch_losses),
            "attribution": self.attribution.to_dict(),
            "timing": self.timing.to_dict(),
            "is_valid": self.is_valid(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LossResult":
        """Create LossResult from a dictionary.

        Args:
            d: Dictionary from previous to_dict() call.

        Returns:
            LossResult instance.
        """
        attribution_raw = d.get("attribution", {})
        timing_raw = d.get("timing", {})

        return cls(
            loss=d.get("loss", 0.0),
            gradient_norm=d.get("gradient_norm", 0.0),
            step=d.get("step", 0),
            micro_batch_losses=tuple(d.get("micro_batch_losses", [])),
            attribution=Attribution.from_dict(attribution_raw),
            timing=Timing.from_dict(timing_raw),
        )
