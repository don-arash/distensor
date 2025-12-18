"""Bottleneck detection and analysis for profiling.

This module provides utilities to detect and classify training bottlenecks
based on timing and resource utilization data.

Bottleneck types:
- **compute**: High GPU utilization, low communication time
- **memory**: Near capacity, potential OOM risk
- **network**: High communication time relative to compute
- **pipeline**: Large bubble fraction in pipeline parallelism
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.profiling.results import StepTiming


class BottleneckType(Enum):
    """Types of training bottlenecks."""

    COMPUTE = "compute"
    MEMORY = "memory"
    NETWORK = "network"
    PIPELINE = "pipeline"
    UNKNOWN = "unknown"


# Thresholds for bottleneck detection
COMMUNICATION_THRESHOLD = 0.3  # >30% time in communication = network bound
PIPELINE_BUBBLE_THRESHOLD = 0.2  # >20% bubble = pipeline bound
MEMORY_UTILIZATION_THRESHOLD = 0.85  # >85% memory = memory bound
COMPUTE_UTILIZATION_THRESHOLD = 0.7  # >70% compute util = compute bound


@dataclass
class BottleneckAnalysis:
    """Results of bottleneck analysis.

    Attributes:
        bottleneck: Primary bottleneck type.
        details: Human-readable explanation.
        scores: Confidence scores for each bottleneck type (0-1).
        metrics: Raw metrics used for analysis.
    """

    bottleneck: BottleneckType
    details: str
    scores: dict[str, float]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, str | dict[str, float]]:
        """Serialize to JSON-compatible dict."""
        return {
            "bottleneck": self.bottleneck.value,
            "details": self.details,
            "scores": self.scores,
            "metrics": self.metrics,
        }


def analyze_bottleneck(
    step_timings: list[StepTiming],
    memory_per_worker: dict[str, float],
    stage_utilization: dict[int, float],
    pipeline_bubble: float,
    gpu_memory_capacity_gb: float = 80.0,
) -> BottleneckAnalysis:
    """Analyze profiling data to identify the primary bottleneck.

    Args:
        step_timings: Per-step timing breakdowns.
        memory_per_worker: Memory usage in GB per worker.
        stage_utilization: Compute utilization per stage (0-1).
        pipeline_bubble: Pipeline bubble fraction (0-1).
        gpu_memory_capacity_gb: GPU memory capacity in GB.

    Returns:
        BottleneckAnalysis with classification and details.
    """
    # Compute aggregate metrics
    avg_total_ms = _average_metric(step_timings, "total_ms")
    avg_forward_ms = _average_metric(step_timings, "forward_ms")
    avg_backward_ms = _average_metric(step_timings, "backward_ms")
    avg_comm_ms = _average_metric(step_timings, "communication_ms")
    avg_data_ms = _average_metric(step_timings, "data_loading_ms")

    # Calculate ratios
    compute_time = avg_forward_ms + avg_backward_ms
    comm_fraction = avg_comm_ms / avg_total_ms if avg_total_ms > 0 else 0.0

    # Average compute utilization across stages
    avg_utilization = (
        sum(stage_utilization.values()) / len(stage_utilization)
        if stage_utilization
        else 0.5
    )

    # Memory pressure
    max_memory = max(memory_per_worker.values()) if memory_per_worker else 0.0
    memory_fraction = max_memory / gpu_memory_capacity_gb

    # Score each bottleneck type
    scores: dict[str, float] = {
        "compute": _compute_score(avg_utilization, comm_fraction),
        "memory": _memory_score(memory_fraction),
        "network": _network_score(comm_fraction, avg_utilization),
        "pipeline": _pipeline_score(pipeline_bubble, len(stage_utilization)),
    }

    # Select primary bottleneck
    bottleneck = max(scores, key=scores.get)  # type: ignore[arg-type]
    bottleneck_type = BottleneckType(bottleneck)

    # Generate details
    details = _generate_details(
        bottleneck_type,
        comm_fraction,
        memory_fraction,
        pipeline_bubble,
        avg_utilization,
        compute_time,
        avg_data_ms,
    )

    metrics = {
        "avg_total_ms": avg_total_ms,
        "avg_compute_ms": compute_time,
        "avg_communication_ms": avg_comm_ms,
        "avg_data_loading_ms": avg_data_ms,
        "communication_fraction": comm_fraction,
        "memory_fraction": memory_fraction,
        "pipeline_bubble": pipeline_bubble,
        "avg_stage_utilization": avg_utilization,
    }

    return BottleneckAnalysis(
        bottleneck=bottleneck_type,
        details=details,
        scores=scores,
        metrics=metrics,
    )


def _average_metric(timings: list[StepTiming], attr: str) -> float:
    """Compute average of a timing attribute."""
    if not timings:
        return 0.0
    values = [getattr(t, attr, 0.0) for t in timings]
    return sum(values) / len(values)


def _compute_score(avg_utilization: float, comm_fraction: float) -> float:
    """Score for compute-bound classification.

    Compute-bound means high GPU utilization and low communication overhead.
    """
    # High utilization + low communication = compute bound
    if avg_utilization > COMPUTE_UTILIZATION_THRESHOLD and comm_fraction < 0.15:
        return 0.9
    if avg_utilization > 0.5 and comm_fraction < 0.2:
        return 0.6
    return avg_utilization * 0.5


def _memory_score(memory_fraction: float) -> float:
    """Score for memory-bound classification."""
    if memory_fraction > MEMORY_UTILIZATION_THRESHOLD:
        return 0.95  # Very likely memory bound
    if memory_fraction > 0.7:
        return 0.5
    return memory_fraction * 0.3


def _network_score(comm_fraction: float, avg_utilization: float) -> float:
    """Score for network-bound classification.

    Network-bound means high communication fraction relative to compute.
    """
    if comm_fraction > COMMUNICATION_THRESHOLD:
        # High communication + low utilization = network bound
        util_penalty = max(0, avg_utilization - 0.5)
        return min(1.0, comm_fraction * 2 - util_penalty)
    return comm_fraction


def _pipeline_score(bubble_fraction: float, num_stages: int) -> float:
    """Score for pipeline-bound classification."""
    if num_stages <= 1:
        return 0.0  # No pipeline parallelism
    if bubble_fraction > PIPELINE_BUBBLE_THRESHOLD:
        return min(1.0, bubble_fraction * 2)
    return bubble_fraction * 0.5


def _generate_details(
    bottleneck: BottleneckType,
    comm_fraction: float,
    memory_fraction: float,
    pipeline_bubble: float,
    avg_utilization: float,
    compute_time: float,
    data_loading_ms: float,
) -> str:
    """Generate human-readable bottleneck details."""
    if bottleneck == BottleneckType.COMPUTE:
        return (
            f"Training is compute-bound with {avg_utilization:.0%} GPU utilization. "
            f"Only {comm_fraction:.0%} of time spent in communication. "
            f"Consider using more efficient kernels or hardware upgrades."
        )

    if bottleneck == BottleneckType.MEMORY:
        return (
            f"Memory utilization at {memory_fraction:.0%} of capacity. "
            f"Risk of OOM on larger batches. "
            f"Consider activation checkpointing, smaller micro-batches, or more TP."
        )

    if bottleneck == BottleneckType.NETWORK:
        return (
            f"Network-bound with {comm_fraction:.0%} time in communication. "
            f"GPU utilization only {avg_utilization:.0%}. "
            f"Consider gradient compression, larger batches, or better connectivity."
        )

    if bottleneck == BottleneckType.PIPELINE:
        return (
            f"Pipeline bubble overhead is {pipeline_bubble:.0%}. "
            f"Consider increasing micro-batches or rebalancing stages."
        )

    # Check if data loading is a hidden bottleneck
    if data_loading_ms > compute_time * 0.2:
        return (
            f"Data loading ({data_loading_ms:.0f}ms) may be a bottleneck. "
            f"Consider prefetching or more I/O workers."
        )

    return "Unable to identify a clear bottleneck. System may be well-balanced."


def classify_bottleneck(
    communication_overhead: float,
    pipeline_bubble: float,
    memory_utilization: float,
    compute_utilization: float,
) -> BottleneckType:
    """Simple bottleneck classification from overhead metrics.

    Args:
        communication_overhead: Fraction of time in communication.
        pipeline_bubble: Fraction of time in pipeline bubble.
        memory_utilization: Memory utilization fraction (0-1).
        compute_utilization: Compute utilization fraction (0-1).

    Returns:
        Primary BottleneckType.
    """
    # Priority order: memory > network > pipeline > compute
    if memory_utilization > MEMORY_UTILIZATION_THRESHOLD:
        return BottleneckType.MEMORY

    if communication_overhead > COMMUNICATION_THRESHOLD:
        return BottleneckType.NETWORK

    if pipeline_bubble > PIPELINE_BUBBLE_THRESHOLD:
        return BottleneckType.PIPELINE

    if compute_utilization > COMPUTE_UTILIZATION_THRESHOLD:
        return BottleneckType.COMPUTE

    return BottleneckType.UNKNOWN

