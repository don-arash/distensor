"""Recommendation generation for training optimization.

This module generates actionable recommendations based on profiling results
and bottleneck analysis. Recommendations can be automatic (apply with one call)
or manual (require user action).

Example recommendations:
- "Increase TP to 4 for better memory distribution"
- "Move lm_head to separate stage (reduce Stage 3 memory by 2GB)"
- "Reduce micro_batch_size to avoid OOM"
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from distensor.nn import DistributedModel
    from distensor.profiling.bottleneck import BottleneckAnalysis


class RecommendationType(Enum):
    """Types of optimization recommendations."""

    REBALANCE = "rebalance"
    CONFIG_CHANGE = "config_change"
    SHARDING = "sharding"
    MEMORY = "memory"
    COMMUNICATION = "communication"
    DATA_LOADING = "data_loading"


@dataclass
class Recommendation:
    """A single optimization recommendation.

    Attributes:
        type: Category of recommendation.
        description: Human-readable description.
        expected_improvement: Expected improvement from applying this.
        automatic: Whether this can be auto-applied.
        priority: Priority (1=highest, 5=lowest).
        config_changes: Configuration changes for automatic application.
    """

    type: RecommendationType
    description: str
    expected_improvement: str
    automatic: bool
    priority: int = 3
    config_changes: dict[str, Any] | None = None

    def apply(
        self,
        model: DistributedModel,
    ) -> DistributedModel:
        """Apply this recommendation to a model.

        Args:
            model: The distributed model to modify.

        Returns:
            Modified model with recommendation applied.

        Raises:
            NotImplementedError: If recommendation is not automatic.
        """
        if not self.automatic:
            raise NotImplementedError(
                f"Recommendation '{self.description}' requires manual intervention"
            )

        # Apply config changes if available
        if self.config_changes:
            return _apply_config_changes(model, self.config_changes)

        return model

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "type": self.type.value,
            "description": self.description,
            "expected_improvement": self.expected_improvement,
            "automatic": self.automatic,
            "priority": self.priority,
            "config_changes": self.config_changes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recommendation:
        """Create Recommendation from a dictionary."""
        return cls(
            type=RecommendationType(data.get("type", "config_change")),
            description=data.get("description", ""),
            expected_improvement=data.get("expected_improvement", ""),
            automatic=data.get("automatic", False),
            priority=data.get("priority", 3),
            config_changes=data.get("config_changes"),
        )


def generate_recommendations(
    analysis: BottleneckAnalysis,
    memory_per_worker: dict[str, float],
    stage_utilization: dict[int, float],
    parallel_config: Any | None = None,
    gpu_memory_capacity_gb: float = 80.0,
) -> list[Recommendation]:
    """Generate recommendations based on bottleneck analysis.

    Args:
        analysis: Bottleneck analysis results.
        memory_per_worker: Memory usage in GB per worker.
        stage_utilization: Compute utilization per stage.
        parallel_config: Current parallel configuration.
        gpu_memory_capacity_gb: GPU memory capacity in GB.

    Returns:
        List of Recommendation objects, sorted by priority.
    """
    recommendations: list[Recommendation] = []

    # Get bottleneck type as string
    bottleneck = analysis.bottleneck.value

    # Generate recommendations based on bottleneck type
    if bottleneck == "memory":
        recommendations.extend(
            _generate_memory_recommendations(
                memory_per_worker,
                parallel_config,
                gpu_memory_capacity_gb,
            )
        )

    if bottleneck == "network":
        recommendations.extend(
            _generate_network_recommendations(
                analysis.metrics.get("communication_fraction", 0.0),
                parallel_config,
            )
        )

    if bottleneck == "pipeline":
        recommendations.extend(
            _generate_pipeline_recommendations(
                analysis.metrics.get("pipeline_bubble", 0.0),
                stage_utilization,
            )
        )

    if bottleneck == "compute":
        recommendations.extend(
            _generate_compute_recommendations(
                stage_utilization,
            )
        )

    # Always check for stage imbalance
    imbalance_recs = _check_stage_imbalance(stage_utilization)
    recommendations.extend(imbalance_recs)

    # Sort by priority
    recommendations.sort(key=lambda r: r.priority)

    return recommendations


def _generate_memory_recommendations(
    memory_per_worker: dict[str, float],
    parallel_config: Any | None,
    gpu_memory_capacity_gb: float,
) -> list[Recommendation]:
    """Generate memory-related recommendations."""
    recs: list[Recommendation] = []
    max_memory = max(memory_per_worker.values()) if memory_per_worker else 0.0
    memory_fraction = max_memory / gpu_memory_capacity_gb

    if memory_fraction > 0.9:
        recs.append(
            Recommendation(
                type=RecommendationType.MEMORY,
                description="Critical: Memory near capacity. Reduce micro_batch_size immediately.",
                expected_improvement="Reduce memory usage by 20-40%",
                automatic=False,
                priority=1,
            )
        )

    if memory_fraction > 0.75:
        recs.append(
            Recommendation(
                type=RecommendationType.MEMORY,
                description="Enable activation checkpointing to reduce memory footprint.",
                expected_improvement="Reduce activation memory by 50-70%",
                automatic=False,
                priority=2,
            )
        )

    # Suggest more TP if available
    current_tp = getattr(parallel_config, "tensor_parallel", 1) if parallel_config else 1
    if current_tp < 8 and memory_fraction > 0.7:
        new_tp = min(current_tp * 2, 8)
        recs.append(
            Recommendation(
                type=RecommendationType.SHARDING,
                description=f"Increase tensor_parallel from {current_tp} to {new_tp}.",
                expected_improvement=f"Reduce per-worker memory by ~{(1 - current_tp / new_tp) * 100:.0f}%",
                automatic=True,
                priority=2,
                config_changes={"tensor_parallel": new_tp},
            )
        )

    return recs


def _generate_network_recommendations(
    comm_fraction: float,
    parallel_config: Any | None,
) -> list[Recommendation]:
    """Generate network-related recommendations."""
    recs: list[Recommendation] = []

    if comm_fraction > 0.4:
        recs.append(
            Recommendation(
                type=RecommendationType.COMMUNICATION,
                description="Consider enabling gradient compression to reduce communication.",
                expected_improvement="Reduce communication by 2-4x",
                automatic=False,
                priority=2,
            )
        )

    if comm_fraction > 0.3:
        current_dp = getattr(parallel_config, "data_parallel", 1) if parallel_config else 1
        if current_dp > 1:
            recs.append(
                Recommendation(
                    type=RecommendationType.CONFIG_CHANGE,
                    description="Increase batch size to amortize communication overhead.",
                    expected_improvement="Reduce relative communication overhead",
                    automatic=False,
                    priority=2,
                )
            )

    # Suggest better allreduce algorithm
    current_op = getattr(parallel_config, "allreduce_op", "ring") if parallel_config else "ring"
    if current_op == "ring" and comm_fraction > 0.25:
        recs.append(
            Recommendation(
                type=RecommendationType.CONFIG_CHANGE,
                description="Switch to 'hierarchical' or 'tree' allreduce for better scaling.",
                expected_improvement="Reduce communication latency by 10-30%",
                automatic=True,
                priority=3,
                config_changes={"allreduce_op": "hierarchical"},
            )
        )

    return recs


def _generate_pipeline_recommendations(
    bubble_fraction: float,
    stage_utilization: dict[int, float],
) -> list[Recommendation]:
    """Generate pipeline-related recommendations."""
    recs: list[Recommendation] = []

    if bubble_fraction > 0.3:
        recs.append(
            Recommendation(
                type=RecommendationType.CONFIG_CHANGE,
                description="Increase micro_batch count to reduce pipeline bubble.",
                expected_improvement=f"Reduce bubble from {bubble_fraction:.0%} to ~{bubble_fraction / 2:.0%}",
                automatic=False,
                priority=1,
            )
        )

    # Check for imbalanced stages
    if stage_utilization:
        max_util = max(stage_utilization.values())
        min_util = min(stage_utilization.values())
        if max_util > 0 and min_util / max_util < 0.7:
            recs.append(
                Recommendation(
                    type=RecommendationType.REBALANCE,
                    description="Rebalance pipeline stages - significant utilization variance detected.",
                    expected_improvement="Improve throughput by 10-30%",
                    automatic=False,
                    priority=2,
                )
            )

    return recs


def _generate_compute_recommendations(
    stage_utilization: dict[int, float],
) -> list[Recommendation]:
    """Generate compute-related recommendations."""
    recs: list[Recommendation] = []

    avg_util = sum(stage_utilization.values()) / len(stage_utilization) if stage_utilization else 0

    if avg_util > 0.85:
        recs.append(
            Recommendation(
                type=RecommendationType.CONFIG_CHANGE,
                description="System is well-optimized. Consider increasing batch size if memory allows.",
                expected_improvement="Higher throughput with same hardware",
                automatic=False,
                priority=4,
            )
        )
    elif avg_util < 0.5:
        recs.append(
            Recommendation(
                type=RecommendationType.CONFIG_CHANGE,
                description="Low GPU utilization. Increase batch size or check for I/O bottlenecks.",
                expected_improvement="Better hardware utilization",
                automatic=False,
                priority=2,
            )
        )

    return recs


def _check_stage_imbalance(
    stage_utilization: dict[int, float],
) -> list[Recommendation]:
    """Check for stage imbalance and generate recommendations."""
    recs: list[Recommendation] = []

    if len(stage_utilization) < 2:
        return recs

    # Find the slowest stage
    slowest_stage = max(stage_utilization, key=stage_utilization.get)  # type: ignore[arg-type]
    slowest_util = stage_utilization[slowest_stage]
    avg_util = sum(stage_utilization.values()) / len(stage_utilization)

    if slowest_util > avg_util * 1.3:
        recs.append(
            Recommendation(
                type=RecommendationType.REBALANCE,
                description=f"Stage {slowest_stage} is overloaded. Consider moving layers to adjacent stages.",
                expected_improvement="Better load balance across pipeline",
                automatic=False,
                priority=2,
            )
        )

    return recs


def _apply_config_changes(
    model: DistributedModel,
    changes: dict[str, Any],
) -> DistributedModel:
    """Apply configuration changes to create a new model.

    Note: This creates a new model with updated configuration.
    The actual model architecture remains the same.
    """
    from distensor.core.config import ParallelConfig
    from distensor.nn import DistributedModel as DM

    current_config = model.parallel_config

    # Build new config with changes
    new_config_dict = current_config.to_dict()
    for key, value in changes.items():
        if key in new_config_dict:
            new_config_dict[key] = value

    new_config = ParallelConfig(**new_config_dict)

    # Create new model with updated config
    # Note: This is a simplified implementation - actual re-sharding
    # would require more complex logic
    return DM(
        model=model._model,
        parallel_config=new_config,
        stage_mapping=model.stage_mapping,
        tensor_parallel_spec=model.tensor_parallel_spec,
    )


def apply_recommendations(
    model: DistributedModel,
    recommendations: list[Recommendation],
) -> DistributedModel:
    """Apply all automatic recommendations to a model.

    Args:
        model: The distributed model to optimize.
        recommendations: List of recommendations to apply.

    Returns:
        New DistributedModel with automatic recommendations applied.
    """
    result = model
    for rec in recommendations:
        if rec.automatic:
            try:
                result = rec.apply(result)
            except NotImplementedError:
                continue
    return result
