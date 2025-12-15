"""Partition plan representation with visualization for distributed models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from distensor.core.config import ParallelConfig  # noqa: TC001
from distensor.nn.sharding import StageMapping, TensorParallelSpec  # noqa: TC001


@dataclass
class StageInfo:
    """Information about a single pipeline stage.

    Attributes:
        stage_id: Pipeline stage ID (0-indexed)
        modules: Module names in this stage
        estimated_memory_gb: Estimated GPU memory usage in GB
        estimated_params: Number of parameters in this stage
        estimated_flops: Estimated FLOPs for forward pass
        workers_per_replica: Number of workers for this stage (TP degree)
    """

    stage_id: int
    modules: tuple[str, ...]
    estimated_memory_gb: float = 0.0
    estimated_params: int = 0
    estimated_flops: int = 0
    workers_per_replica: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stage_id": self.stage_id,
            "modules": list(self.modules),
            "estimated_memory_gb": self.estimated_memory_gb,
            "estimated_params": self.estimated_params,
            "estimated_flops": self.estimated_flops,
            "workers_per_replica": self.workers_per_replica,
        }


@dataclass
class PartitionPlan:
    """Complete partition plan for distributed model execution.

    Created from user-provided sharding configuration after validation.
    Contains all information needed for distributed execution.

    Attributes:
        stages: Information about each pipeline stage
        parallel_config: Active parallelism configuration
        tensor_specs: Parameter sharding info per stage (keyed by param name)
        total_workers: Total workers required
        workers_per_replica: Workers per pipeline replica (TP x PP)
        dp_replicas: Number of data parallel replicas
    """

    stages: tuple[StageInfo, ...] = field(default_factory=tuple)
    parallel_config: ParallelConfig | None = None
    tensor_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    total_workers: int = 0
    workers_per_replica: int = 1
    dp_replicas: int = 1

    @classmethod
    def from_sharding(
        cls,
        stage_mapping: StageMapping,
        parallel_config: ParallelConfig,
        tensor_spec: TensorParallelSpec | None = None,
        stage_stats: dict[int, dict[str, Any]] | None = None,
    ) -> PartitionPlan:
        """Create a partition plan from sharding configuration.

        Args:
            stage_mapping: User-defined stage mapping
            parallel_config: Parallelism configuration
            tensor_spec: Optional tensor parallel specification
            stage_stats: Optional dict of stage_id to stats (memory_gb, params, flops)

        Returns:
            PartitionPlan ready for execution
        """
        stats = stage_stats or {}

        stages = []
        for stage_id in sorted(stage_mapping.stages.keys()):
            modules = stage_mapping.stages[stage_id]
            stage_stat = stats.get(stage_id, {})
            stages.append(
                StageInfo(
                    stage_id=stage_id,
                    modules=modules,
                    estimated_memory_gb=stage_stat.get("memory_gb", 0.0),
                    estimated_params=stage_stat.get("params", 0),
                    estimated_flops=stage_stat.get("flops", 0),
                    workers_per_replica=parallel_config.tensor_parallel,
                )
            )

        tp = parallel_config.tensor_parallel
        pp = parallel_config.pipeline_parallel
        dp = parallel_config.data_parallel

        # Build tensor specs dict
        spec_dict: dict[str, dict[str, Any]] = {}
        if tensor_spec:
            for pattern, spec in tensor_spec.specs.items():
                spec_dict[pattern] = spec.to_dict()

        return cls(
            stages=tuple(stages),
            parallel_config=parallel_config,
            tensor_specs=spec_dict,
            total_workers=dp * tp * pp,
            workers_per_replica=tp * pp,
            dp_replicas=dp,
        )

    @property
    def num_stages(self) -> int:
        """Number of pipeline stages."""
        return len(self.stages)

    @property
    def total_params(self) -> int:
        """Total parameters across all stages."""
        return sum(s.estimated_params for s in self.stages)

    @property
    def total_memory_gb(self) -> float:
        """Total estimated memory in GB."""
        return sum(s.estimated_memory_gb for s in self.stages)

    def summary(self) -> str:
        """Generate a text summary of the partition plan.

        Returns:
            Human-readable summary string
        """
        lines = [
            "Partition Plan Summary",
            "=" * 40,
            "",
        ]

        if self.parallel_config:
            cfg = self.parallel_config
            lines.extend(
                [
                    "Parallelism Configuration:",
                    f"  Data Parallel (DP):     {cfg.data_parallel}",
                    f"  Tensor Parallel (TP):   {cfg.tensor_parallel}",
                    f"  Pipeline Parallel (PP): {cfg.pipeline_parallel}",
                    "",
                ]
            )

        lines.extend(
            [
                "Worker Allocation:",
                f"  Workers per replica: {self.workers_per_replica}",
                f"  DP replicas:         {self.dp_replicas}",
                f"  Total workers:       {self.total_workers}",
                "",
                "Pipeline Stages:",
            ]
        )

        for stage in self.stages:
            # Format modules - show first few and count
            mod_list = list(stage.modules)
            if len(mod_list) <= 3:
                mod_str = ", ".join(mod_list)
            else:
                mod_str = f"{mod_list[0]}, ..., {mod_list[-1]} ({len(mod_list)} modules)"

            lines.extend(
                [
                    f"  Stage {stage.stage_id}:",
                    f"    Modules: {mod_str}",
                    f"    Memory:  {stage.estimated_memory_gb:.1f} GB",
                    f"    Params:  {stage.estimated_params:,}",
                ]
            )

        lines.append("")
        lines.append(f"Total Parameters: {self.total_params:,}")
        lines.append(f"Total Memory:     {self.total_memory_gb:.1f} GB")

        return "\n".join(lines)

    def visualize(self) -> str:
        """Generate ASCII visualization of the partition plan.

        Returns:
            ASCII art representation
        """
        if not self.stages:
            return "Empty partition plan"

        if self.parallel_config:
            tp = self.parallel_config.tensor_parallel
            pp = self.parallel_config.pipeline_parallel
            dp = self.parallel_config.data_parallel
        else:
            tp, pp, dp = 1, len(self.stages), 1

        lines = [
            f"Pipeline Stage Layout (TP={tp}, PP={pp}, DP={dp})",
            "═" * 50,
            "",
            "User-Defined Stages:",
            "─" * 20,
        ]

        for stage in self.stages:
            mem_str = f"{stage.estimated_memory_gb:.1f} GB" if stage.estimated_memory_gb else "N/A"
            param_str = f"{stage.estimated_params / 1e9:.1f}B" if stage.estimated_params else "N/A"

            lines.append(
                f"Stage {stage.stage_id} ({stage.workers_per_replica} workers/replica)     "
                f"Memory: {mem_str}    Params: {param_str}"
            )

            # Show module tree
            for i, module in enumerate(stage.modules[:5]):
                prefix = "└── " if i == min(4, len(stage.modules) - 1) else "├── "
                lines.append(f"{prefix}{module}")

            if len(stage.modules) > 5:
                lines.append(f"    ... and {len(stage.modules) - 5} more modules")

            lines.append("")

        # System allocation section
        lines.extend(
            [
                "System Allocation:",
                "─" * 18,
                f"Workers per replica: {self.workers_per_replica} ({tp} TP x {pp} PP)",
                f"Total workers: {self.total_workers} ({self.workers_per_replica} x {dp} DP)",
            ]
        )

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stages": [s.to_dict() for s in self.stages],
            "parallel_config": (self.parallel_config.to_dict() if self.parallel_config else None),
            "tensor_specs": self.tensor_specs,
            "total_workers": self.total_workers,
            "workers_per_replica": self.workers_per_replica,
            "dp_replicas": self.dp_replicas,
        }
