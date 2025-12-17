"""Deep debugging utilities for distributed training.

This module provides dataclasses for detailed diagnostics that are
expensive to collect and should only be requested when debugging.

Example:
    Requesting diagnostics:

    >>> diag = result.get_diagnostics(
    ...     include_gradient_histograms=True,
    ...     include_activation_stats=True,
    ... )
    >>> print(diag.summary())

    Checking for problematic gradients:

    >>> for name, stats in diag.gradient_stats.items():
    ...     if stats.num_nan > 0 or stats.num_inf > 0:
    ...         print(f"WARNING: {name} has bad values")
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TensorStats:
    """Statistical summary of a tensor.

    Attributes:
        mean: Mean value.
        std: Standard deviation.
        min: Minimum value.
        max: Maximum value.
        num_zeros: Number of zero elements.
        num_nan: Number of NaN elements.
        num_inf: Number of Inf elements.
    """

    mean: float = 0.0
    std: float = 0.0
    min: float = 0.0
    max: float = 0.0
    num_zeros: int = 0
    num_nan: int = 0
    num_inf: int = 0

    def has_bad_values(self) -> bool:
        """Check if tensor has NaN or Inf values."""
        return self.num_nan > 0 or self.num_inf > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "num_zeros": self.num_zeros,
            "num_nan": self.num_nan,
            "num_inf": self.num_inf,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TensorStats":
        """Create TensorStats from a dictionary."""
        return cls(
            mean=d.get("mean", 0.0),
            std=d.get("std", 0.0),
            min=d.get("min", 0.0),
            max=d.get("max", 0.0),
            num_zeros=d.get("num_zeros", 0),
            num_nan=d.get("num_nan", 0),
            num_inf=d.get("num_inf", 0),
        )


@dataclass(frozen=True)
class Histogram:
    """Histogram of tensor values.

    Attributes:
        bins: Bin edge values (N+1 values for N bins).
        counts: Count per bin (N values).
        min_val: Minimum value in the distribution.
        max_val: Maximum value in the distribution.
    """

    bins: tuple[float, ...] = field(default_factory=tuple)
    counts: tuple[int, ...] = field(default_factory=tuple)
    min_val: float = 0.0
    max_val: float = 0.0

    @property
    def total_count(self) -> int:
        """Total number of elements in the histogram."""
        return sum(self.counts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "bins": list(self.bins),
            "counts": list(self.counts),
            "min_val": self.min_val,
            "max_val": self.max_val,
            "total_count": self.total_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Histogram":
        """Create Histogram from a dictionary."""
        return cls(
            bins=tuple(d.get("bins", [])),
            counts=tuple(d.get("counts", [])),
            min_val=d.get("min_val", 0.0),
            max_val=d.get("max_val", 0.0),
        )


@dataclass(frozen=True)
class MemorySnapshot:
    """GPU memory usage snapshot.

    Attributes:
        allocated_bytes: Currently allocated bytes.
        reserved_bytes: Total reserved bytes from allocator.
        peak_allocated_bytes: Peak allocated bytes since start.
        by_category: Breakdown by category (weights, activations, gradients).
    """

    allocated_bytes: int = 0
    reserved_bytes: int = 0
    peak_allocated_bytes: int = 0
    by_category: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "allocated_bytes": self.allocated_bytes,
            "reserved_bytes": self.reserved_bytes,
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "by_category": dict(self.by_category),
            # Convenience fields in GB
            "allocated_gb": self.allocated_bytes / (1024**3),
            "reserved_gb": self.reserved_bytes / (1024**3),
            "peak_allocated_gb": self.peak_allocated_bytes / (1024**3),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemorySnapshot":
        """Create MemorySnapshot from a dictionary."""
        return cls(
            allocated_bytes=d.get("allocated_bytes", 0),
            reserved_bytes=d.get("reserved_bytes", 0),
            peak_allocated_bytes=d.get("peak_allocated_bytes", 0),
            by_category=dict(d.get("by_category", {})),
        )


@dataclass(frozen=True)
class Diagnostics:
    """Deep debugging diagnostics for a training step.

    These diagnostics are expensive to collect (require worker communication)
    and should only be requested when debugging issues.

    Attributes:
        gradient_histograms: Per-layer gradient value histograms.
        gradient_stats: Per-layer gradient statistics.
        activation_stats: Per-layer activation statistics.
        weight_stats: Per-layer weight statistics.
        memory_snapshot: GPU memory state at time of collection.
    """

    gradient_histograms: dict[str, Histogram] = field(default_factory=dict)
    gradient_stats: dict[str, TensorStats] = field(default_factory=dict)
    activation_stats: dict[str, TensorStats] = field(default_factory=dict)
    weight_stats: dict[str, TensorStats] = field(default_factory=dict)
    memory_snapshot: MemorySnapshot | None = None

    def summary(self) -> str:
        """Generate a text summary of diagnostics.

        Returns:
            Human-readable summary string.
        """
        lines = ["=== Diagnostics Summary ==="]

        # Gradient summary
        if self.gradient_stats:
            lines.append(f"\nGradients ({len(self.gradient_stats)} layers):")
            bad_grads = [
                name for name, stats in self.gradient_stats.items() if stats.has_bad_values()
            ]
            if bad_grads:
                lines.append(f"  WARNING: Bad values in {len(bad_grads)} layers: {bad_grads[:5]}")
            else:
                lines.append("  All gradients OK (no NaN/Inf)")

            # Show top 3 by gradient norm (using max as proxy)
            sorted_by_norm = sorted(
                self.gradient_stats.items(), key=lambda x: abs(x[1].max), reverse=True
            )[:3]
            lines.append("  Largest gradients:")
            for name, stats in sorted_by_norm:
                lines.append(f"    {name}: max={stats.max:.4e}, mean={stats.mean:.4e}")

        # Activation summary
        if self.activation_stats:
            lines.append(f"\nActivations ({len(self.activation_stats)} layers):")
            bad_acts = [
                name for name, stats in self.activation_stats.items() if stats.has_bad_values()
            ]
            if bad_acts:
                lines.append(f"  WARNING: Bad values in {len(bad_acts)} layers: {bad_acts[:5]}")
            else:
                lines.append("  All activations OK (no NaN/Inf)")

        # Weight summary
        if self.weight_stats:
            lines.append(f"\nWeights ({len(self.weight_stats)} layers):")
            zero_heavy = [name for name, stats in self.weight_stats.items() if stats.num_zeros > 0]
            if zero_heavy:
                lines.append(f"  Layers with zeros: {len(zero_heavy)}")

        # Memory summary
        if self.memory_snapshot:
            mem = self.memory_snapshot
            lines.append("\nMemory:")
            lines.append(f"  Allocated: {mem.allocated_bytes / (1024**3):.2f} GB")
            lines.append(f"  Peak: {mem.peak_allocated_bytes / (1024**3):.2f} GB")
            if mem.by_category:
                lines.append("  By category:")
                for cat, bytes_val in mem.by_category.items():
                    lines.append(f"    {cat}: {bytes_val / (1024**3):.2f} GB")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict for UI forwarding."""
        return {
            "gradient_histograms": {k: v.to_dict() for k, v in self.gradient_histograms.items()},
            "gradient_stats": {k: v.to_dict() for k, v in self.gradient_stats.items()},
            "activation_stats": {k: v.to_dict() for k, v in self.activation_stats.items()},
            "weight_stats": {k: v.to_dict() for k, v in self.weight_stats.items()},
            "memory_snapshot": self.memory_snapshot.to_dict() if self.memory_snapshot else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Diagnostics":
        """Create Diagnostics from a dictionary."""
        gradient_histograms = {
            k: Histogram.from_dict(v) for k, v in d.get("gradient_histograms", {}).items()
        }
        gradient_stats = {
            k: TensorStats.from_dict(v) for k, v in d.get("gradient_stats", {}).items()
        }
        activation_stats = {
            k: TensorStats.from_dict(v) for k, v in d.get("activation_stats", {}).items()
        }
        weight_stats = {k: TensorStats.from_dict(v) for k, v in d.get("weight_stats", {}).items()}
        mem_raw = d.get("memory_snapshot")
        memory_snapshot = MemorySnapshot.from_dict(mem_raw) if mem_raw else None

        return cls(
            gradient_histograms=gradient_histograms,
            gradient_stats=gradient_stats,
            activation_stats=activation_stats,
            weight_stats=weight_stats,
            memory_snapshot=memory_snapshot,
        )
