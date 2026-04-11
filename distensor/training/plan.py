"""Execution plan types for compiled distributed training.

This module defines the immutable plan produced by the training compiler:
- AlgorithmSelection: Selected algorithms for pipeline/optimizer/comm.
- PlanInvariants: Assumptions about topology and boundaries.
- ExecutionPlan: Immutable snapshot of compile-time decisions.

Input sharding policy types (InputKeyRule, InputShardingPolicy, etc.) are
defined in distensor.core.config for use in ParallelConfig.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from distensor.core.config import (
    DEFAULT_INPUT_POLICY,
    REPLICATE,
    REPLICATE_OPTIONAL,
    SHARD_DIM0,
    SHARD_DIM0_OPTIONAL,
    InputKeyMode,
    InputKeyRule,
    InputShardingPolicy,
)

if TYPE_CHECKING:
    from distensor.sync.groups import WorkerTopology

# Re-export input policy types for convenience
__all__ = [
    "DEFAULT_INPUT_POLICY",
    "REPLICATE",
    "REPLICATE_OPTIONAL",
    "SHARD_DIM0",
    "SHARD_DIM0_OPTIONAL",
    "AlgorithmSelection",
    "ExecutionPlan",
    "InputKeyMode",
    "InputKeyRule",
    "InputShardingPolicy",
    "PPBoundarySemantics",
    "PlanInvariants",
]


@dataclass(frozen=True)
class AlgorithmSelection:
    """Selected algorithms for each distributed operation family.

    Attributes:
        pipeline_schedule: Pipeline schedule algorithm (gpipe, 1f1b, interleaved).
        optimizer_strategy: Optimizer/state distribution (dp, zero1, zero2, zero3).
        allreduce_algorithm: AllReduce algorithm (ring, tree, etc.).

    Example:
        >>> from distensor.training.plan import AlgorithmSelection
        >>> selection = AlgorithmSelection(pipeline_schedule="1f1b", optimizer_strategy="dp")
        >>> selection.allreduce_algorithm
        'ring'
    """

    pipeline_schedule: str = "1f1b"
    optimizer_strategy: str = "dp"
    allreduce_algorithm: str = "ring"

    def __post_init__(self) -> None:
        valid_schedules = {"gpipe", "1f1b", "interleaved"}
        if self.pipeline_schedule not in valid_schedules:
            raise ValueError(
                f"pipeline_schedule must be one of {valid_schedules}, "
                f"got {self.pipeline_schedule!r}"
            )
        valid_opt = {"dp", "zero1", "zero2", "zero3"}
        if self.optimizer_strategy not in valid_opt:
            raise ValueError(
                f"optimizer_strategy must be one of {valid_opt}, got {self.optimizer_strategy!r}"
            )


class PPBoundarySemantics(Enum):
    """Semantics for tensor shapes at pipeline stage boundaries.

    Example:
        >>> from distensor.training.plan import PPBoundarySemantics
        >>> PPBoundarySemantics.TP_SHARDED.value
        'tp_sharded'
    """

    REPLICATED = "replicated"  # Activations are identical across TP ranks
    TP_SHARDED = "tp_sharded"  # Activations are sharded by TP rank


@dataclass(frozen=True)
class PlanInvariants:
    """Invariants and assumptions about the execution plan.

    These are validated at compile time and assumed by the runtime.

    Attributes:
        pp_boundary_semantics: Whether PP boundary activations are replicated or TP-sharded.
        last_stage_loss_replicated: Whether loss at last stage is replicated across TP ranks.
        dp_splits_data: Whether DP replicas get disjoint data (True) or identical (False).

    Example:
        >>> from distensor.training.plan import PlanInvariants, PPBoundarySemantics
        >>> inv = PlanInvariants(pp_boundary_semantics=PPBoundarySemantics.REPLICATED)
        >>> inv.dp_splits_data
        True
    """

    pp_boundary_semantics: PPBoundarySemantics = PPBoundarySemantics.TP_SHARDED
    last_stage_loss_replicated: bool = True
    dp_splits_data: bool = True


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable execution plan produced by the training compiler.

    Contains all compile-time decisions needed to execute training steps:
    - Topology and group assignments
    - Algorithm selections
    - Input sharding policy
    - Invariants and assumptions

    The runtime executes according to this plan without making policy decisions.

    Attributes:
        job_id: Job identifier.
        topology: Worker topology with group assignments.
        algorithms: Selected algorithms for each operation family.
        input_policy: Input sharding policy for dict batches.
        invariants: Plan invariants and assumptions.
        micro_batch_size: Size of each micro-batch.
        grad_accum_steps: Number of gradient accumulation steps.
        metadata: Additional metadata (e.g., model name, compile timestamp).

    Example:
        >>> from distensor.core.config import InputShardingPolicy, ParallelConfig
        >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
        >>> from distensor.training.plan import AlgorithmSelection, ExecutionPlan, PlanInvariants
        >>> topology = WorkerTopology(
        ...     parallel_config=ParallelConfig(
        ...         data_parallel=1, tensor_parallel=1, pipeline_parallel=1
        ...     ),
        ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
        ... )
        >>> plan = ExecutionPlan(
        ...     job_id="job-1",
        ...     topology=topology,
        ...     algorithms=AlgorithmSelection(),
        ...     input_policy=InputShardingPolicy(),
        ...     invariants=PlanInvariants(),
        ...     micro_batch_size=1,
        ... )
        >>> plan.total_workers
        1
    """

    job_id: str
    topology: WorkerTopology
    algorithms: AlgorithmSelection
    input_policy: InputShardingPolicy
    invariants: PlanInvariants
    micro_batch_size: int
    grad_accum_steps: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")

    @property
    def dp_degree(self) -> int:
        """Data parallel degree from topology.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.plan import (
            ...     AlgorithmSelection,
            ...     ExecutionPlan,
            ...     PlanInvariants,
            ... )
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(
            ...         data_parallel=2, tensor_parallel=1, pipeline_parallel=1
            ...     ),
            ...     positions=(
            ...         WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),
            ...         WorkerPosition(worker_id="w2", dp_rank=1, tp_rank=0, pp_stage=0),
            ...     ),
            ... )
            >>> plan = ExecutionPlan(
            ...     job_id="job-1",
            ...     topology=topology,
            ...     algorithms=AlgorithmSelection(),
            ...     input_policy=InputShardingPolicy(),
            ...     invariants=PlanInvariants(),
            ...     micro_batch_size=1,
            ... )
            >>> plan.dp_degree
            2
        """
        return self.topology.parallel_config.data_parallel

    @property
    def tp_degree(self) -> int:
        """Tensor parallel degree from topology.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.plan import (
            ...     AlgorithmSelection,
            ...     ExecutionPlan,
            ...     PlanInvariants,
            ... )
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(
            ...         data_parallel=1, tensor_parallel=2, pipeline_parallel=1
            ...     ),
            ...     positions=(
            ...         WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),
            ...         WorkerPosition(worker_id="w2", dp_rank=0, tp_rank=1, pp_stage=0),
            ...     ),
            ... )
            >>> plan = ExecutionPlan(
            ...     job_id="job-1",
            ...     topology=topology,
            ...     algorithms=AlgorithmSelection(),
            ...     input_policy=InputShardingPolicy(),
            ...     invariants=PlanInvariants(),
            ...     micro_batch_size=1,
            ... )
            >>> plan.tp_degree
            2
        """
        return self.topology.parallel_config.tensor_parallel

    @property
    def pp_degree(self) -> int:
        """Pipeline parallel degree from topology.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.plan import (
            ...     AlgorithmSelection,
            ...     ExecutionPlan,
            ...     PlanInvariants,
            ... )
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(
            ...         data_parallel=1, tensor_parallel=1, pipeline_parallel=2
            ...     ),
            ...     positions=(
            ...         WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),
            ...         WorkerPosition(worker_id="w2", dp_rank=0, tp_rank=0, pp_stage=1),
            ...     ),
            ... )
            >>> plan = ExecutionPlan(
            ...     job_id="job-1",
            ...     topology=topology,
            ...     algorithms=AlgorithmSelection(),
            ...     input_policy=InputShardingPolicy(),
            ...     invariants=PlanInvariants(),
            ...     micro_batch_size=1,
            ... )
            >>> plan.pp_degree
            2
        """
        return self.topology.parallel_config.pipeline_parallel

    @property
    def total_workers(self) -> int:
        """Total number of workers.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.plan import (
            ...     AlgorithmSelection,
            ...     ExecutionPlan,
            ...     PlanInvariants,
            ... )
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(
            ...         data_parallel=1, tensor_parallel=1, pipeline_parallel=1
            ...     ),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> plan = ExecutionPlan(
            ...     job_id="job-1",
            ...     topology=topology,
            ...     algorithms=AlgorithmSelection(),
            ...     input_policy=InputShardingPolicy(),
            ...     invariants=PlanInvariants(),
            ...     micro_batch_size=1,
            ... )
            >>> plan.total_workers
            1
        """
        return self.topology.num_workers

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for logging/debugging.

        Example:
            >>> from distensor.core.config import ParallelConfig
            >>> from distensor.sync.groups import WorkerPosition, WorkerTopology
            >>> from distensor.training.plan import (
            ...     AlgorithmSelection,
            ...     ExecutionPlan,
            ...     PlanInvariants,
            ... )
            >>> topology = WorkerTopology(
            ...     parallel_config=ParallelConfig(
            ...         data_parallel=1, tensor_parallel=1, pipeline_parallel=1
            ...     ),
            ...     positions=(WorkerPosition(worker_id="w1", dp_rank=0, tp_rank=0, pp_stage=0),),
            ... )
            >>> plan = ExecutionPlan(
            ...     job_id="job-1",
            ...     topology=topology,
            ...     algorithms=AlgorithmSelection(),
            ...     input_policy=InputShardingPolicy(),
            ...     invariants=PlanInvariants(),
            ...     micro_batch_size=1,
            ... )
            >>> "job_id" in plan.to_dict()
            True
        """
        return {
            "job_id": self.job_id,
            "topology": self.topology.to_dict(),
            "algorithms": {
                "pipeline_schedule": self.algorithms.pipeline_schedule,
                "optimizer_strategy": self.algorithms.optimizer_strategy,
                "allreduce_algorithm": self.algorithms.allreduce_algorithm,
            },
            "input_policy": {
                "rules": {
                    k: {"mode": v.mode.value, "shard_dim": v.shard_dim, "required": v.required}
                    for k, v in self.input_policy.rules.items()
                },
                "allow_extra_keys": self.input_policy.allow_extra_keys,
            },
            "invariants": {
                "pp_boundary_semantics": self.invariants.pp_boundary_semantics.value,
                "last_stage_loss_replicated": self.invariants.last_stage_loss_replicated,
                "dp_splits_data": self.invariants.dp_splits_data,
            },
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        cfg = self.topology.parallel_config
        return (
            f"ExecutionPlan(job={self.job_id!r}, "
            f"DP={cfg.data_parallel}, TP={cfg.tensor_parallel}, PP={cfg.pipeline_parallel}, "
            f"schedule={self.algorithms.pipeline_schedule!r}, "
            f"micro_batch={self.micro_batch_size})"
        )
