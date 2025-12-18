"""ProfileResult dataclass for profiling output.

This module defines the ProfileResult dataclass that encapsulates all
profiling metrics, bottleneck analysis, and recommendations.

Example:
    >>> result = profile_training(model, config, loader, num_steps=10)
    >>> print(result.summary())
    >>> print(f"Bottleneck: {result.bottleneck}")
    >>> for rec in result.recommendations:
    ...     print(f"  - {rec.description}")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from distensor.core.config import ParallelConfig
    from distensor.nn import DistributedModel
    from distensor.profiling.recommendations import Recommendation


@dataclass
class StepTiming:
    """Timing breakdown for a single profiling step.

    Attributes:
        step: Step index.
        total_ms: Total step time in milliseconds.
        forward_ms: Forward pass time in milliseconds.
        backward_ms: Backward pass time in milliseconds.
        communication_ms: Communication time in milliseconds.
        data_loading_ms: Data loading time in milliseconds.
    """

    step: int
    total_ms: float
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    communication_ms: float = 0.0
    data_loading_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "step": self.step,
            "total_ms": self.total_ms,
            "forward_ms": self.forward_ms,
            "backward_ms": self.backward_ms,
            "communication_ms": self.communication_ms,
            "data_loading_ms": self.data_loading_ms,
        }


@dataclass
class ProfileResult:
    """Result from training profiling run.

    Contains actual measurements, bottleneck analysis, and recommendations
    for optimization.

    Attributes:
        actual_throughput: Samples per second (or tokens per second).
        actual_memory_per_worker: Memory usage in GB per worker.
        actual_time_per_step_ms: Average time per step in milliseconds.
        bottleneck: Primary bottleneck type ("compute", "memory", "network", "pipeline").
        bottleneck_details: Human-readable explanation of the bottleneck.
        stage_utilization: Compute utilization fraction per pipeline stage.
        communication_overhead: Fraction of time spent in communication.
        pipeline_bubble: Fraction of time in pipeline bubble.
        warnings: List of warning messages.
        recommendations: List of optimization recommendations.
        step_timings: Per-step timing breakdowns.
        num_steps: Number of profiling steps executed.
        parallel_config: Parallel configuration used during profiling.
    """

    actual_throughput: float
    actual_memory_per_worker: dict[str, float] = field(default_factory=dict)
    actual_time_per_step_ms: float = 0.0

    bottleneck: str = "unknown"
    bottleneck_details: str = ""

    stage_utilization: dict[int, float] = field(default_factory=dict)
    communication_overhead: float = 0.0
    pipeline_bubble: float = 0.0

    warnings: list[str] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)

    step_timings: list[StepTiming] = field(default_factory=list)
    num_steps: int = 0
    parallel_config: ParallelConfig | None = None

    def apply_recommendations(
        self,
        model: DistributedModel,
    ) -> DistributedModel:
        """Apply automatic recommendations to the model.

        Applies all recommendations that have `automatic=True`. Returns a new
        DistributedModel with the optimizations applied.

        Args:
            model: The distributed model to optimize.

        Returns:
            New DistributedModel with recommendations applied.
        """
        from distensor.profiling.recommendations import apply_recommendations

        return apply_recommendations(model, self.recommendations)

    def summary(self) -> str:
        """Generate a human-readable summary of profiling results.

        Returns:
            Multi-line string summarizing the profiling results.
        """
        lines = [
            "Training Profile Results",
            "=" * 50,
            "",
            "Performance Metrics:",
            f"  Throughput:     {self.actual_throughput:.2f} samples/sec",
            f"  Time per step:  {self.actual_time_per_step_ms:.2f} ms",
            f"  Steps profiled: {self.num_steps}",
            "",
        ]

        # Memory usage
        if self.actual_memory_per_worker:
            lines.append("Memory per Worker:")
            for worker_id, mem_gb in sorted(self.actual_memory_per_worker.items()):
                lines.append(f"  {worker_id}: {mem_gb:.2f} GB")
            lines.append("")

        # Bottleneck analysis
        lines.extend(
            [
                "Bottleneck Analysis:",
                f"  Type:    {self.bottleneck}",
                f"  Details: {self.bottleneck_details}",
                "",
            ]
        )

        # Overhead breakdown
        lines.extend(
            [
                "Overhead Breakdown:",
                f"  Communication: {self.communication_overhead:.1%}",
                f"  Pipeline bubble: {self.pipeline_bubble:.1%}",
                "",
            ]
        )

        # Stage utilization
        if self.stage_utilization:
            lines.append("Stage Utilization:")
            for stage_id, util in sorted(self.stage_utilization.items()):
                lines.append(f"  Stage {stage_id}: {util:.1%}")
            lines.append("")

        # Warnings
        if self.warnings:
            lines.append("Warnings:")
            for warning in self.warnings:
                lines.append(f"  ⚠ {warning}")
            lines.append("")

        # Recommendations
        if self.recommendations:
            lines.append("Recommendations:")
            for i, rec in enumerate(self.recommendations, 1):
                auto_tag = " [auto]" if rec.automatic else ""
                lines.append(f"  {i}. {rec.description}{auto_tag}")
                if rec.expected_improvement:
                    lines.append(f"     Expected: {rec.expected_improvement}")
            lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "actual_throughput": self.actual_throughput,
            "actual_memory_per_worker": self.actual_memory_per_worker,
            "actual_time_per_step_ms": self.actual_time_per_step_ms,
            "bottleneck": self.bottleneck,
            "bottleneck_details": self.bottleneck_details,
            "stage_utilization": {str(k): v for k, v in self.stage_utilization.items()},
            "communication_overhead": self.communication_overhead,
            "pipeline_bubble": self.pipeline_bubble,
            "warnings": self.warnings,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "step_timings": [t.to_dict() for t in self.step_timings],
            "num_steps": self.num_steps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileResult:
        """Create ProfileResult from a dictionary.

        Args:
            data: Dictionary from previous to_dict() call.

        Returns:
            ProfileResult instance.
        """
        from distensor.profiling.recommendations import Recommendation

        step_timings = [
            StepTiming(
                step=t["step"],
                total_ms=t["total_ms"],
                forward_ms=t.get("forward_ms", 0.0),
                backward_ms=t.get("backward_ms", 0.0),
                communication_ms=t.get("communication_ms", 0.0),
                data_loading_ms=t.get("data_loading_ms", 0.0),
            )
            for t in data.get("step_timings", [])
        ]

        recommendations = [
            Recommendation.from_dict(r) for r in data.get("recommendations", [])
        ]

        stage_util = {
            int(k): v for k, v in data.get("stage_utilization", {}).items()
        }

        return cls(
            actual_throughput=data.get("actual_throughput", 0.0),
            actual_memory_per_worker=data.get("actual_memory_per_worker", {}),
            actual_time_per_step_ms=data.get("actual_time_per_step_ms", 0.0),
            bottleneck=data.get("bottleneck", "unknown"),
            bottleneck_details=data.get("bottleneck_details", ""),
            stage_utilization=stage_util,
            communication_overhead=data.get("communication_overhead", 0.0),
            pipeline_bubble=data.get("pipeline_bubble", 0.0),
            warnings=data.get("warnings", []),
            recommendations=recommendations,
            step_timings=step_timings,
            num_steps=data.get("num_steps", 0),
        )

