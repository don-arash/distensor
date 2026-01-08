"""Model analysis for distributed training optimization."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn  # noqa: TC002

from distensor.graph import GraphAnalyzer
from distensor.nn.sharding import StageMapping  # noqa: TC001

logger = logging.getLogger(__name__)

@dataclass
class Analysis:
    """Analysis results for a model with user-defined sharding.

    Provides insights into memory usage, compute distribution, and
    potential issues with the sharding configuration.

    Attributes:
        memory_per_stage: Estimated memory in GB per stage
        compute_per_stage: Estimated FLOPs per stage
        params_per_stage: Parameter count per stage
        balance_score: Score from 0-1 (1 = perfectly balanced)
        estimated_bubble_fraction: Pipeline bubble overhead fraction
        warnings: List of potential issues with sharding
    """

    memory_per_stage: dict[int, float] = field(default_factory=dict)
    compute_per_stage: dict[int, int] = field(default_factory=dict)
    params_per_stage: dict[int, int] = field(default_factory=dict)
    balance_score: float = 0.0
    estimated_bubble_fraction: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "memory_per_stage": {str(k): v for k, v in self.memory_per_stage.items()},
            "compute_per_stage": {str(k): v for k, v in self.compute_per_stage.items()},
            "params_per_stage": {str(k): v for k, v in self.params_per_stage.items()},
            "balance_score": self.balance_score,
            "estimated_bubble_fraction": self.estimated_bubble_fraction,
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        """Generate a human-readable summary.

        Returns:
            Text summary of analysis results
        """
        lines = [
            "Model Analysis",
            "=" * 40,
            "",
        ]

        lines.append("Per-Stage Breakdown:")
        for stage_id in sorted(self.memory_per_stage.keys()):
            mem = self.memory_per_stage.get(stage_id, 0.0)
            flops = self.compute_per_stage.get(stage_id, 0)
            params = self.params_per_stage.get(stage_id, 0)

            lines.append(f"  Stage {stage_id}:")
            lines.append(f"    Memory: {mem:.2f} GB")
            lines.append(f"    FLOPs:  {flops / 1e9:.2f}G")
            lines.append(f"    Params: {params / 1e6:.1f}M")

        lines.extend(
            [
                "",
                f"Balance Score: {self.balance_score:.2%}",
                f"Estimated Bubble Fraction: {self.estimated_bubble_fraction:.2%}",
            ]
        )

        if self.warnings:
            lines.extend(["", "Warnings:"])
            for warning in self.warnings:
                lines.append(f"  ⚠ {warning}")

        return "\n".join(lines)


def analyze_model(
    model: nn.Module,
    stage_mapping: StageMapping,
    input_shape: tuple[int, ...] | None = None,
) -> Analysis:
    """Analyze a model with the given stage mapping.

    Provides memory and compute estimates per stage, balance metrics,
    and warnings about potential issues.

    Args:
        model: PyTorch model, or DistributedModel to analyze
        stage_mapping: User-defined stage mapping
        input_shape: Optional input shape for more accurate estimation
    Returns:
        Analysis with per-stage metrics and warnings
    """

    # Trace and analyze the model
    example_input = None
    if input_shape is None:
        logger.warning("No input shape provided, FLOPs and memory estimates will not be calculated")
    else:
        example_input = torch.randn(*input_shape)

    analyzer = GraphAnalyzer(model)
    graph_result = analyzer.analyze(example_input=example_input)

    # Build module to stage mapping
    module_to_stage: dict[str, int] = {}
    for stage_id, modules in stage_mapping.stages.items():
        for module in modules:
            module_to_stage[module] = stage_id

    # Calculate per-stage stats
    memory_per_stage: dict[int, float] = dict.fromkeys(stage_mapping.stages, 0.0)
    compute_per_stage: dict[int, int] = dict.fromkeys(stage_mapping.stages, 0)
    params_per_stage: dict[int, int] = dict.fromkeys(stage_mapping.stages, 0)

    # Map nodes to stages
    for node in graph_result.nodes:
        if node.module_name:
            # Find which stage this module belongs to
            stage_id = module_to_stage.get(node.module_name)
            if stage_id is not None:
                compute_per_stage[stage_id] += node.estimated_flops
                memory_per_stage[stage_id] += node.estimated_memory_bytes / 1e9

    # Map parameters to stages
    for param_name, shape in graph_result.parameter_shapes.items():
        # Extract module name from param name
        parts = param_name.rsplit(".", 1)
        module_name = parts[0] if len(parts) > 1 else param_name

        stage_id = module_to_stage.get(module_name)
        if stage_id is not None:
            numel = 1
            for dim in shape:
                numel *= dim
            params_per_stage[stage_id] += numel
            # 4 bytes per param (float32) + gradients + optimizer states
            memory_per_stage[stage_id] += (numel * 4 * 4) / 1e9

    # Calculate balance score
    balance_score = 1.0
    if compute_per_stage:
        computes = [v for v in compute_per_stage.values() if v > 0]
        if computes:
            min_compute = min(computes)
            max_compute = max(computes)
            balance_score = min_compute / max_compute if max_compute > 0 else 1.0

    # Estimate pipeline bubble fraction
    # Bubble = (PP - 1) / (PP - 1 + micro_batches)
    # Assuming micro_batches = PP (common setup)
    pp = stage_mapping.num_stages
    bubble_fraction = (pp - 1) / (2 * pp - 1) if pp > 1 else 0.0

    # Generate warnings
    warnings = _generate_warnings(
        memory_per_stage,
        compute_per_stage,
        params_per_stage,
        stage_mapping,
    )

    return Analysis(
        memory_per_stage=memory_per_stage,
        compute_per_stage=compute_per_stage,
        params_per_stage=params_per_stage,
        balance_score=balance_score,
        estimated_bubble_fraction=bubble_fraction,
        warnings=warnings,
    )


def _generate_warnings(
    memory_per_stage: dict[int, float],
    compute_per_stage: dict[int, int],
    params_per_stage: dict[int, int],
    stage_mapping: StageMapping,
) -> list[str]:
    """Generate warnings about potential issues with sharding."""
    warnings = []

    # Check for imbalanced stages (>20% variance)
    if compute_per_stage:
        computes = [v for v in compute_per_stage.values() if v > 0]
        if len(computes) >= 2:
            mean_compute = sum(computes) / len(computes)
            for stage_id, compute in compute_per_stage.items():
                if compute > 0 and mean_compute > 0:
                    variance = abs(compute - mean_compute) / mean_compute
                    if variance > 0.2:
                        pct = (compute / mean_compute - 1) * 100
                        if pct > 0:
                            warnings.append(
                                f"Stage {stage_id} has {pct:.0f}% more compute than average"
                            )
                        else:
                            warnings.append(
                                f"Stage {stage_id} has {abs(pct):.0f}% less compute than average"
                            )

    # Check for memory pressure (>80GB typically problematic)
    for stage_id, memory in memory_per_stage.items():
        if memory > 80:
            warnings.append(f"Stage {stage_id} estimated at {memory:.1f}GB - may exceed GPU memory")

    # Check for empty stages
    for stage_id, params in params_per_stage.items():
        if params == 0:
            modules = stage_mapping.stages.get(stage_id, ())
            warnings.append(
                f"Stage {stage_id} has 0 mapped parameters. Modules: {list(modules)[:3]}"
            )

    return warnings
