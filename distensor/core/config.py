"""Configuration dataclasses for disTensor."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum

from distensor.core.exceptions import ConfigurationError

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        """Backport of StrEnum for Python 3.10."""


class AllReduceOp(StrEnum):
    """Collective algorithm for allreduce operations."""

    RING = "ring"
    TREE = "tree"
    BUTTERFLY = "butterfly"
    DIRECT = "direct"
    HIERARCHICAL = "hierarchical"
    RECURSIVE_HALVING_DOUBLING = "recursive_halving_doubling"


class PipelineSchedule(StrEnum):
    """Pipeline schedule algorithm."""

    GPIPE = "gpipe"
    ONE_F_ONE_B = "1f1b"
    INTERLEAVED = "interleaved"


class OptimizerStrategy(StrEnum):
    """Optimizer/state distribution strategy."""

    DP = "dp"
    ZERO1 = "zero1"
    ZERO2 = "zero2"
    ZERO3 = "zero3"


class InputKeyMode(Enum):
    """How to handle an input key across DP ranks."""

    SHARD = "shard"  # Slice along shard_dim, distribute to DP ranks
    REPLICATE = "replicate"  # Identical value on all DP ranks


@dataclass(frozen=True)
class InputKeyRule:
    """Rule for a single input key in a dict batch.

    Attributes:
        mode: Whether to shard or replicate this key.
        shard_dim: Dimension to slice along when sharding (default 0 = batch dim).
        required: Whether this key must be present.
    """

    mode: InputKeyMode = InputKeyMode.SHARD
    shard_dim: int = 0
    required: bool = True

    def __post_init__(self) -> None:
        if self.shard_dim < 0:
            raise ConfigurationError(
                f"shard_dim must be >= 0, got {self.shard_dim}",
                {"shard_dim": self.shard_dim},
            )


# Convenience constants for common rules
SHARD_DIM0 = InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=True)
SHARD_DIM0_OPTIONAL = InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=False)
REPLICATE = InputKeyRule(mode=InputKeyMode.REPLICATE, required=True)
REPLICATE_OPTIONAL = InputKeyRule(mode=InputKeyMode.REPLICATE, required=False)


@dataclass(frozen=True)
class InputShardingPolicy:
    """Policy for sharding dict batch inputs across DP replicas.

    Specifies which keys to shard vs replicate, which dimension to shard on,
    and whether keys are required. Used by the compiler to validate batches
    and by the runtime to split inputs correctly.

    Attributes:
        rules: Mapping from key name to sharding rule.
        allow_extra_keys: If False, reject keys not in rules.
        default_rule: Rule for keys not explicitly listed (when allow_extra_keys=True).

    Example:
        >>> policy = InputShardingPolicy(
        ...     rules={
        ...         "input_ids": SHARD_DIM0,
        ...         "attention_mask": SHARD_DIM0,
        ...         "labels": SHARD_DIM0,
        ...         "task_id": REPLICATE_OPTIONAL,
        ...     },
        ...     allow_extra_keys=False,
        ... )
    """

    rules: dict[str, InputKeyRule] = field(default_factory=dict)
    allow_extra_keys: bool = False
    default_rule: InputKeyRule = field(default_factory=lambda: SHARD_DIM0)

    def get_rule(self, key: str) -> InputKeyRule | None:
        """Get rule for a key, or default if allowed, or None."""
        if key in self.rules:
            return self.rules[key]
        if self.allow_extra_keys:
            return self.default_rule
        return None

    def required_keys(self) -> set[str]:
        """Return set of required key names."""
        return {k for k, v in self.rules.items() if v.required}

    def sharded_keys(self) -> set[str]:
        """Return set of keys that are sharded (not replicated)."""
        return {k for k, v in self.rules.items() if v.mode == InputKeyMode.SHARD}

    def replicated_keys(self) -> set[str]:
        """Return set of keys that are replicated."""
        return {k for k, v in self.rules.items() if v.mode == InputKeyMode.REPLICATE}

    def to_dict(self) -> dict[str, object]:
        """Serialize to dict for logging/transport."""
        return {
            "rules": {
                k: {"mode": v.mode.value, "shard_dim": v.shard_dim, "required": v.required}
                for k, v in self.rules.items()
            },
            "allow_extra_keys": self.allow_extra_keys,
        }


# Default policy: shard common keys on dim 0, reject unknown keys
DEFAULT_INPUT_POLICY = InputShardingPolicy(
    rules={
        "input_ids": SHARD_DIM0,
        "attention_mask": SHARD_DIM0_OPTIONAL,
        "token_type_ids": SHARD_DIM0_OPTIONAL,
        "labels": SHARD_DIM0,
        "inputs": SHARD_DIM0_OPTIONAL,  # Common fallback key
        "targets": SHARD_DIM0_OPTIONAL,  # Common fallback key
    },
    allow_extra_keys=False,
)


@dataclass(frozen=True)
class ParallelConfig:
    """Configuration for 4D parallelism strategy.

    Attributes:
        data_parallel: Number of data parallel replicas (default: 1).
        tensor_parallel: Degree of tensor parallelism (default: 1).
        pipeline_parallel: Number of pipeline stages (default: 1).
        sequence_parallel: Sequence dimension parallelism (default: 1).
        allreduce_op: Collective algorithm for allreduce (default: AllReduceOp.RING).
            Accepts AllReduceOp enum or string (e.g., "ring", "tree").
        pipeline_schedule: Pipeline schedule algorithm (default: PipelineSchedule.ONE_F_ONE_B).
            Accepts PipelineSchedule enum or string (e.g., "gpipe", "1f1b", "interleaved").
        optimizer_strategy: Optimizer/state distribution (default: OptimizerStrategy.DP).
            Accepts OptimizerStrategy enum or string (e.g., "dp", "zero1", "zero2", "zero3").
        input_sharding_policy: Policy for sharding dict inputs across DP replicas.
            If None, uses DEFAULT_INPUT_POLICY.
    """

    data_parallel: int = 1
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    sequence_parallel: int = 1
    allreduce_op: AllReduceOp | str = AllReduceOp.RING
    pipeline_schedule: PipelineSchedule | str = PipelineSchedule.ONE_F_ONE_B
    optimizer_strategy: OptimizerStrategy | str = OptimizerStrategy.DP
    input_sharding_policy: InputShardingPolicy | None = None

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
        # Sequence parallelism is declared in the proto + config surface
        # (the hub's TopologyRegistry even iterates over sp_degree) but
        # the worker-side fabric does not implement it end-to-end:
        # WorkerTopology drops sp_rank, there are no SP collectives in
        # distensor.sync, and no kernel partitions activations along the
        # sequence dimension. Silently accepting sequence_parallel > 1
        # would ship a misconfigured training run that still looks like
        # it's DP x TP x PP under the hood — the exact silent-stub shape
        # the 2026-04-17 audit was chasing. Fail loud instead; when SP
        # lands end-to-end this check is the single site to relax.
        if self.sequence_parallel > 1:
            raise ConfigurationError(
                f"sequence_parallel={self.sequence_parallel} is not yet "
                "implemented end-to-end. The config accepts the field for "
                "forward-compatibility, but WorkerTopology, the sync layer, "
                "and kernels do not yet partition activations along the "
                "sequence dimension. Use sequence_parallel=1 until SP support "
                "lands.",
                {"sequence_parallel": self.sequence_parallel},
            )
        # Coerce strings to enums for early validation + IDE discoverability.
        # StrEnum values compare equal to their string, so downstream code
        # that does `if config.allreduce_op == "ring"` still works.
        try:
            object.__setattr__(self, "allreduce_op", AllReduceOp(self.allreduce_op))
            object.__setattr__(self, "pipeline_schedule", PipelineSchedule(self.pipeline_schedule))
            object.__setattr__(
                self, "optimizer_strategy", OptimizerStrategy(self.optimizer_strategy)
            )
        except ValueError as e:
            raise ConfigurationError(
                str(e),
                {
                    "allreduce_op": str(self.allreduce_op),
                    "pipeline_schedule": str(self.pipeline_schedule),
                    "optimizer_strategy": str(self.optimizer_strategy),
                },
            ) from e

    @property
    def total_workers(self) -> int:
        """Total number of workers required.

        Sequence parallel operates within TP groups and does not require
        additional workers, so: total = dp * tp * pp.
        """
        return self.data_parallel * self.tensor_parallel * self.pipeline_parallel

    def to_dict(self) -> dict[str, object]:
        """Serialize to dict for transport."""
        policy = self.input_sharding_policy or DEFAULT_INPUT_POLICY
        return {
            "data_parallel": self.data_parallel,
            "tensor_parallel": self.tensor_parallel,
            "pipeline_parallel": self.pipeline_parallel,
            "sequence_parallel": self.sequence_parallel,
            "allreduce_op": self.allreduce_op.value,
            "pipeline_schedule": self.pipeline_schedule.value,
            "optimizer_strategy": self.optimizer_strategy.value,
            "input_sharding_policy": policy.to_dict(),
        }

    def get_input_policy(self) -> InputShardingPolicy:
        """Get the input sharding policy, defaulting to DEFAULT_INPUT_POLICY."""
        return self.input_sharding_policy or DEFAULT_INPUT_POLICY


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
