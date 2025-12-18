"""Training profiling module for disTensor.

This module provides profiling functionality that measures actual performance
before full training runs. It allows users to identify bottlenecks, validate
configurations, and receive actionable recommendations for optimization.

Key components:

- **profile_training**: Main profiling function that runs short passes
- **ProfileResult**: Results dataclass with metrics and recommendations
- **Recommendation**: Actionable optimization suggestions
- **BottleneckType**: Enumeration of bottleneck categories

Example:
    Basic profiling usage:

    >>> import distensor as ds
    >>> from distensor.profiling import profile_training
    >>>
    >>> result = profile_training(
    ...     model=dist_model,
    ...     parallel_config=config,
    ...     data_loader=loader,
    ...     num_steps=10,
    ... )
    >>>
    >>> # View results
    >>> print(result.summary())
    >>>
    >>> # Check bottleneck
    >>> if result.bottleneck == "memory":
    ...     print("Consider reducing batch size")
    >>>
    >>> # Apply automatic recommendations
    >>> optimized_model = result.apply_recommendations(dist_model)

    Detailed analysis:

    >>> # Access metrics
    >>> print(f"Throughput: {result.actual_throughput:.2f} samples/sec")
    >>> print(f"Time per step: {result.actual_time_per_step_ms:.2f} ms")
    >>>
    >>> # Per-stage utilization
    >>> for stage, util in result.stage_utilization.items():
    ...     print(f"Stage {stage}: {util:.1%}")
    >>>
    >>> # Review recommendations
    >>> for rec in result.recommendations:
    ...     print(f"- {rec.description}")
    ...     if rec.automatic:
    ...         print(f"  (Can be auto-applied)")
"""

from distensor.profiling.bottleneck import (
    BottleneckAnalysis,
    BottleneckType,
    analyze_bottleneck,
    classify_bottleneck,
)
from distensor.profiling.recommendations import (
    Recommendation,
    RecommendationType,
    apply_recommendations,
    generate_recommendations,
)
from distensor.profiling.results import ProfileResult, StepTiming
from distensor.profiling.runner import profile_training

__all__ = [
    "BottleneckAnalysis",
    "BottleneckType",
    "ProfileResult",
    "Recommendation",
    "RecommendationType",
    "StepTiming",
    "analyze_bottleneck",
    "apply_recommendations",
    "classify_bottleneck",
    "generate_recommendations",
    "profile_training",
]

