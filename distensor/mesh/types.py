"""Domain dataclasses for mesh discovery with UI-serializable output."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any


@dataclass(frozen=True)
class AvailabilityWindow:
    """Time window for predicted worker availability.

    Attributes:
        start_time: When the window starts
        end_time: When the window ends
        expected_workers: Number of workers expected during this window
        confidence: Confidence in prediction (0.0 to 1.0)
    """

    start_time: datetime
    end_time: datetime
    expected_workers: int
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "expected_workers": self.expected_workers,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class MeshInfo:
    """Information about current mesh state.

    Attributes:
        total_workers: Total workers registered in the mesh
        available_workers: Workers currently available for jobs
        gpu_breakdown: GPU type to count mapping
        region_breakdown: Region to worker count mapping
        availability_windows: Predicted availability windows
        queried_at: When this info was fetched
    """

    total_workers: int
    available_workers: int
    gpu_breakdown: dict[str, int]
    region_breakdown: dict[str, int]
    availability_windows: list[AvailabilityWindow] = field(default_factory=list)
    queried_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "total_workers": self.total_workers,
            "available_workers": self.available_workers,
            "gpu_breakdown": dict(self.gpu_breakdown),
            "region_breakdown": dict(self.region_breakdown),
            "availability_windows": [w.to_dict() for w in self.availability_windows],
            "queried_at": self.queried_at.isoformat(),
        }


@dataclass(frozen=True)
class LayerProfile:
    """Profile of an individual model layer.

    Attributes:
        name: Layer name/identifier
        layer_type: Type of layer (attention, mlp, embedding, etc.)
        params: Parameter count
        memory_bytes: Memory footprint in bytes
        estimated_flops: Estimated FLOPs for forward pass
    """

    name: str
    layer_type: str
    params: int
    memory_bytes: int
    estimated_flops: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "name": self.name,
            "layer_type": self.layer_type,
            "params": self.params,
            "memory_bytes": self.memory_bytes,
            "estimated_flops": self.estimated_flops,
        }


@dataclass(frozen=True)
class ModelProfile:
    """Profile of a PyTorch model for resource estimation.

    Attributes:
        total_params: Total parameter count
        trainable_params: Trainable parameter count
        param_memory_bytes: Memory for parameters
        estimated_activation_memory_bytes: Per-sample activation memory
        estimated_flops_per_sample: FLOPs per forward pass
        layer_breakdown: Per-layer analysis
        recommendations: Profiling recommendations
    """

    total_params: int
    trainable_params: int
    param_memory_bytes: int
    estimated_activation_memory_bytes: int = 0
    estimated_flops_per_sample: int = 0
    layer_breakdown: dict[str, LayerProfile] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "param_memory_bytes": self.param_memory_bytes,
            "estimated_activation_memory_bytes": self.estimated_activation_memory_bytes,
            "estimated_flops_per_sample": self.estimated_flops_per_sample,
            "layer_breakdown": {k: v.to_dict() for k, v in self.layer_breakdown.items()},
            "recommendations": list(self.recommendations),
        }


@dataclass(frozen=True)
class Availability:
    """Availability check result for a parallel configuration.

    Attributes:
        feasible: Whether the config can run with current mesh
        workers_available: Current available workers
        workers_required: Workers needed for config
        estimated_start_time: When job could start
        estimated_wait_minutes: Queue wait time in minutes
        issues: List of issues or warnings
        confidence: Confidence in the estimate (0.0 to 1.0)
    """

    feasible: bool
    workers_available: int
    workers_required: int
    estimated_start_time: datetime | None = None
    estimated_wait_minutes: int | None = None
    issues: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "feasible": self.feasible,
            "workers_available": self.workers_available,
            "workers_required": self.workers_required,
            "estimated_start_time": (
                self.estimated_start_time.isoformat() if self.estimated_start_time else None
            ),
            "estimated_wait_minutes": self.estimated_wait_minutes,
            "issues": list(self.issues),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class FeasibilityReport:
    """Report on whether a parallel config is feasible.

    Attributes:
        feasible: Can this config run with current mesh?
        workers_required: Total workers needed (DP x TP x PP)
        workers_available: Workers available in mesh
        estimated_memory_per_stage: Memory in GB per pipeline stage
        memory_fits: All stages fit in available GPU memory
        estimated_throughput: Samples/second estimate
        estimated_cost_per_hour: Cost per hour estimate
        issues: Problems with the config
        warnings: Potential concerns
    """

    feasible: bool
    workers_required: int
    workers_available: int
    estimated_memory_per_stage: dict[int, float] = field(default_factory=dict)
    memory_fits: bool = True
    estimated_throughput: float = 0.0
    estimated_cost_per_hour: float = 0.0
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "feasible": self.feasible,
            "workers_required": self.workers_required,
            "workers_available": self.workers_available,
            "estimated_memory_per_stage": {
                str(k): v for k, v in self.estimated_memory_per_stage.items()
            },
            "memory_fits": self.memory_fits,
            "estimated_throughput": self.estimated_throughput,
            "estimated_cost_per_hour": self.estimated_cost_per_hour,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed breakdown of training costs.

    Attributes:
        compute_cost: GPU-hours cost
        network_cost: Data transfer cost
        storage_cost: Checkpoint storage cost
        overhead_cost: Platform overhead
    """

    compute_cost: float = 0.0
    network_cost: float = 0.0
    storage_cost: float = 0.0
    overhead_cost: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "compute_cost": self.compute_cost,
            "network_cost": self.network_cost,
            "storage_cost": self.storage_cost,
            "overhead_cost": self.overhead_cost,
        }


@dataclass(frozen=True)
class CostEstimate:
    """Cost estimate for a training job.

    Attributes:
        total_cost: Total estimated cost in USD
        currency: Currency code
        duration: Estimated total duration
        breakdown: Detailed cost breakdown
        confidence: Confidence in estimate (0.0 to 1.0)
        assumptions: Assumptions made for this estimate
    """

    total_cost: float
    currency: str = "USD"
    duration: timedelta = field(default_factory=timedelta)
    breakdown: CostBreakdown = field(default_factory=CostBreakdown)
    confidence: float = 0.8
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "total_cost": self.total_cost,
            "currency": self.currency,
            "duration_seconds": self.duration.total_seconds(),
            "breakdown": self.breakdown.to_dict(),
            "confidence": self.confidence,
            "assumptions": list(self.assumptions),
        }
