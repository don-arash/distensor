"""Configuration dataclasses for disTensor."""

from dataclasses import dataclass, field

from distensor.core.exceptions import ConfigurationError


@dataclass(frozen=True)
class ParallelConfig:
    """Configuration for 4D parallelism strategy.

    Attributes:
        data_parallel: Number of data parallel replicas (default: 1)
        tensor_parallel: Degree of tensor parallelism (default: 1)
        pipeline_parallel: Number of pipeline stages (default: 1)
        sequence_parallel: Sequence dimension parallelism (default: 1)
        allreduce_op: Collective algorithm for allreduce (default: "ring")
    """

    data_parallel: int = 1
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    sequence_parallel: int = 1
    allreduce_op: str = "ring"

    def __post_init__(self) -> None:
        """Validate parallelism configuration."""
        if self.data_parallel < 1:
            raise ConfigurationError(
                "data_parallel must be >= 1",
                {"data_parallel": self.data_parallel},
            )
        if self.tensor_parallel < 1:
            raise ConfigurationError(
                "tensor_parallel must be >= 1",
                {"tensor_parallel": self.tensor_parallel},
            )
        if self.pipeline_parallel < 1:
            raise ConfigurationError(
                "pipeline_parallel must be >= 1",
                {"pipeline_parallel": self.pipeline_parallel},
            )
        if self.sequence_parallel < 1:
            raise ConfigurationError(
                "sequence_parallel must be >= 1",
                {"sequence_parallel": self.sequence_parallel},
            )
        valid_ops = [
            "ring",
            "tree",
            "butterfly",
            "direct",
            "hierarchical",
            "recursive_halving_doubling",
        ]
        if self.allreduce_op not in valid_ops:
            raise ConfigurationError(
                f"allreduce_op must be one of: {', '.join(valid_ops)}",
                {"allreduce_op": self.allreduce_op, "valid": valid_ops},
            )

    @property
    def total_workers(self) -> int:
        """Total number of workers required for this configuration."""
        return self.data_parallel * self.tensor_parallel * self.pipeline_parallel

    def to_dict(self) -> dict[str, int | str]:
        """Serialize to dict for transport."""
        return {
            "data_parallel": self.data_parallel,
            "tensor_parallel": self.tensor_parallel,
            "pipeline_parallel": self.pipeline_parallel,
            "sequence_parallel": self.sequence_parallel,
            "allreduce_op": self.allreduce_op,
        }


@dataclass(frozen=True)
class Requirements:
    """Resource requirements for job execution.

    Attributes:
        min_gpu_memory_gb: Minimum GPU memory in GB
        gpu_types: Acceptable GPU types (e.g., ["A100", "H100"])
        regions: Acceptable cloud regions
        max_workers: Maximum number of workers to allocate
    """

    min_gpu_memory_gb: float | None = None
    gpu_types: list[str] | None = None
    regions: list[str] | None = None
    max_workers: int | None = None

    def __post_init__(self) -> None:
        """Validate requirements."""
        if self.min_gpu_memory_gb is not None and self.min_gpu_memory_gb <= 0:
            raise ConfigurationError(
                "min_gpu_memory_gb must be positive",
                {"min_gpu_memory_gb": self.min_gpu_memory_gb},
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ConfigurationError(
                "max_workers must be >= 1",
                {"max_workers": self.max_workers},
            )

    def to_dict(self) -> dict[str, float | list[str] | int | None]:
        """Serialize to dict for transport."""
        return {
            "min_gpu_memory_gb": self.min_gpu_memory_gb,
            "gpu_types": self.gpu_types,
            "regions": self.regions,
            "max_workers": self.max_workers,
        }


@dataclass(frozen=True)
class JobConfig:
    """Configuration for job execution settings.

    Attributes:
        timeout_hours: Job timeout in hours (default: 24.0)
        packages: Additional Python packages to install
        environment: Environment variables to set
    """

    timeout_hours: float = 24.0
    packages: list[str] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate job configuration."""
        if self.timeout_hours <= 0:
            raise ConfigurationError(
                "timeout_hours must be positive",
                {"timeout_hours": self.timeout_hours},
            )

    def to_dict(self) -> dict[str, float | list[str] | dict[str, str]]:
        """Serialize to dict for transport."""
        return {
            "timeout_hours": self.timeout_hours,
            "packages": list(self.packages),
            "environment": dict(self.environment),
        }
