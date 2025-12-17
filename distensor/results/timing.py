"""Timing breakdown for training operations.

This module provides dataclasses for tracking execution timing during
distributed training steps, including per-stage breakdowns.

Example:
    Analyzing timing breakdown:

    >>> timing = result.timing
    >>> print(f"Total: {timing.total_ms:.1f}ms")
    >>> print(f"Utilization: {timing.get_utilization():.1%}")
    >>> for name, pct in timing.get_breakdown().items():
    ...     print(f"  {name}: {pct:.1%}")
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StageTiming:
    """Timing breakdown for a single pipeline stage.

    Attributes:
        forward_ms: Forward pass time in milliseconds.
        backward_ms: Backward pass time in milliseconds.
        waiting_ms: Time waiting for other stages in milliseconds.
    """

    forward_ms: float = 0.0
    backward_ms: float = 0.0
    waiting_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        """Total time for this stage including waiting."""
        return self.forward_ms + self.backward_ms + self.waiting_ms

    @property
    def compute_ms(self) -> float:
        """Total compute time (forward + backward) excluding waiting."""
        return self.forward_ms + self.backward_ms

    def to_dict(self) -> dict[str, float]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "forward_ms": self.forward_ms,
            "backward_ms": self.backward_ms,
            "waiting_ms": self.waiting_ms,
            "total_ms": self.total_ms,
            "compute_ms": self.compute_ms,
        }


@dataclass(frozen=True)
class Timing:
    """Timing breakdown for a training step.

    Attributes:
        total_ms: Total step time in milliseconds.
        forward_ms: Forward pass total time in milliseconds.
        backward_ms: Backward pass total time in milliseconds.
        communication_ms: AllReduce + P2P time in milliseconds.
        data_loading_ms: Batch streaming time in milliseconds.
        pipeline_bubble_ms: Pipeline bubble overhead in milliseconds.
        stage_times: Per-stage timing breakdown.
    """

    total_ms: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    communication_ms: float = 0.0
    data_loading_ms: float = 0.0
    pipeline_bubble_ms: float = 0.0
    stage_times: dict[int, StageTiming] = field(default_factory=dict)

    def get_utilization(self) -> float:
        """Compute utilization as compute time / total time ratio.

        Returns:
            Utilization ratio between 0.0 and 1.0.
        """
        if self.total_ms <= 0:
            return 0.0
        compute_time = self.forward_ms + self.backward_ms
        return min(compute_time / self.total_ms, 1.0)

    def get_breakdown(self) -> dict[str, float]:
        """Get percentage breakdown of time spent in each category.

        Returns:
            Dictionary mapping category names to fraction of total time.
        """
        if self.total_ms <= 0:
            return {
                "forward": 0.0,
                "backward": 0.0,
                "communication": 0.0,
                "data_loading": 0.0,
                "pipeline_bubble": 0.0,
                "other": 0.0,
            }

        accounted = (
            self.forward_ms
            + self.backward_ms
            + self.communication_ms
            + self.data_loading_ms
            + self.pipeline_bubble_ms
        )
        other = max(0.0, self.total_ms - accounted)

        return {
            "forward": self.forward_ms / self.total_ms,
            "backward": self.backward_ms / self.total_ms,
            "communication": self.communication_ms / self.total_ms,
            "data_loading": self.data_loading_ms / self.total_ms,
            "pipeline_bubble": self.pipeline_bubble_ms / self.total_ms,
            "other": other / self.total_ms,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "total_ms": self.total_ms,
            "forward_ms": self.forward_ms,
            "backward_ms": self.backward_ms,
            "communication_ms": self.communication_ms,
            "data_loading_ms": self.data_loading_ms,
            "pipeline_bubble_ms": self.pipeline_bubble_ms,
            "stage_times": {str(k): v.to_dict() for k, v in self.stage_times.items()},
            "utilization": self.get_utilization(),
            "breakdown": self.get_breakdown(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Timing":
        """Create Timing from a dictionary.

        Args:
            d: Dictionary from previous to_dict() call.

        Returns:
            Timing instance.
        """
        stage_times_raw = d.get("stage_times", {})
        stage_times = {}
        for k, v in stage_times_raw.items():
            stage_times[int(k)] = StageTiming(
                forward_ms=v.get("forward_ms", 0.0),
                backward_ms=v.get("backward_ms", 0.0),
                waiting_ms=v.get("waiting_ms", 0.0),
            )

        return cls(
            total_ms=d.get("total_ms", 0.0),
            forward_ms=d.get("forward_ms", 0.0),
            backward_ms=d.get("backward_ms", 0.0),
            communication_ms=d.get("communication_ms", 0.0),
            data_loading_ms=d.get("data_loading_ms", 0.0),
            pipeline_bubble_ms=d.get("pipeline_bubble_ms", 0.0),
            stage_times=stage_times,
        )
