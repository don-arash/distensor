"""Training execution plan compiler.

Compiles model, topology, and configuration into an immutable ExecutionPlan.
The compiler validates:
- Topology group semantics (DP/TP/PP alignment)
- Input sharding policy (well-formed, no unknown keys, compatible rules)
- Algorithm selections (valid names)

This is the "compile once → execute repeatedly" entry point.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from distensor.core.config import (
    InputKeyMode,
    InputShardingPolicy,
    ParallelConfig,
)
from distensor.core.exceptions import ConfigurationError
from distensor.sync.groups import WorkerPosition, WorkerTopology
from distensor.training.algorithms.comm import list_comm_algorithms
from distensor.training.algorithms.optimizer import list_optimizer_strategies
from distensor.training.algorithms.pipeline import list_pipeline_schedules
from distensor.training.plan import (
    AlgorithmSelection,
    ExecutionPlan,
    PlanInvariants,
    PPBoundarySemantics,
)

if TYPE_CHECKING:
    from distensor.hub.registry.topology import TopologyAssignment

logger = logging.getLogger(__name__)


def topology_from_assignment(assignment: TopologyAssignment) -> WorkerTopology:
    """Convert hub TopologyAssignment to sync WorkerTopology.

    Args:
        assignment: Hub-side topology assignment.

    Returns:
        WorkerTopology for sync/training use.

    Example:
        >>> from distensor.hub.registry.topology import TopologyAssignment, NodePosition
        >>> from distensor.training.compiler import topology_from_assignment
        >>> assignment = TopologyAssignment(
        ...     job_id="job-1",
        ...     dp_degree=1,
        ...     tp_degree=1,
        ...     pp_degree=1,
        ...     positions=[NodePosition(node_id="n1", dp_rank=0, tp_rank=0, pp_stage=0)],
        ... )
        >>> topology = topology_from_assignment(assignment)
        >>> topology.num_workers
        1
    """
    config = ParallelConfig(
        data_parallel=assignment.dp_degree,
        tensor_parallel=assignment.tp_degree,
        pipeline_parallel=assignment.pp_degree,
        sequence_parallel=assignment.sp_degree,
    )
    positions = tuple(
        WorkerPosition(
            worker_id=pos.node_id,
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
        )
        for pos in assignment.positions
    )
    return WorkerTopology(parallel_config=config, positions=positions)


def _validate_topology(topology: WorkerTopology) -> list[str]:
    """Validate topology has expected structure.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors: list[str] = []
    cfg = topology.parallel_config
    dp, tp, pp = cfg.data_parallel, cfg.tensor_parallel, cfg.pipeline_parallel

    # Check all positions are filled
    expected = dp * tp * pp
    if len(topology.positions) != expected:
        errors.append(
            f"Expected {expected} workers (DP={dp} x TP={tp} x PP={pp}), "
            f"got {len(topology.positions)}"
        )
        return errors  # Can't validate further

    # Check all (dp_rank, tp_rank, pp_stage) combinations exist
    seen: set[tuple[int, int, int]] = set()
    for pos in topology.positions:
        key = (pos.dp_rank, pos.tp_rank, pos.pp_stage)
        if key in seen:
            errors.append(
                f"Duplicate position: dp={pos.dp_rank}, tp={pos.tp_rank}, pp={pos.pp_stage}"
            )
        seen.add(key)

        if not (0 <= pos.dp_rank < dp):
            errors.append(f"dp_rank {pos.dp_rank} out of range [0, {dp})")
        if not (0 <= pos.tp_rank < tp):
            errors.append(f"tp_rank {pos.tp_rank} out of range [0, {tp})")
        if not (0 <= pos.pp_stage < pp):
            errors.append(f"pp_stage {pos.pp_stage} out of range [0, {pp})")

    return errors


def _validate_input_policy(policy: InputShardingPolicy) -> list[str]:
    """Validate input sharding policy is well-formed.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors: list[str] = []

    for key, rule in policy.rules.items():
        if rule.mode == InputKeyMode.SHARD and rule.shard_dim < 0:
            errors.append(f"Key {key!r}: shard_dim must be >= 0, got {rule.shard_dim}")

    # Check for conflicting rules (same key with different modes is fine,
    # but warn if default_rule conflicts with allow_extra_keys=False)
    if not policy.allow_extra_keys and not policy.rules:
        errors.append("allow_extra_keys=False but no rules defined; all dict inputs will fail")

    return errors


def _validate_algorithms(config: ParallelConfig) -> list[str]:
    """Validate algorithm selections are registered.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors: list[str] = []

    valid_schedules = list_pipeline_schedules()
    if config.pipeline_schedule not in valid_schedules:
        errors.append(
            f"pipeline_schedule {config.pipeline_schedule!r} not registered. "
            f"Available: {', '.join(valid_schedules)}"
        )

    valid_opt = list_optimizer_strategies()
    if config.optimizer_strategy not in valid_opt:
        errors.append(
            f"optimizer_strategy {config.optimizer_strategy!r} not registered. "
            f"Available: {', '.join(valid_opt)}"
        )

    valid_comm = list_comm_algorithms()
    if config.allreduce_op not in valid_comm:
        errors.append(
            f"allreduce_op {config.allreduce_op!r} not registered. "
            f"Available: {', '.join(valid_comm)}"
        )

    return errors


def _validate_cross_constraints(config: ParallelConfig) -> list[str]:
    """Validate cross-constraints between algorithm choices and parallelism config.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors: list[str] = []

    # ZeRO-3 requires DP > 1 (otherwise there's nothing to shard across)
    if config.optimizer_strategy == "zero3" and config.data_parallel <= 1:
        errors.append(
            f"optimizer_strategy='zero3' requires data_parallel > 1 "
            f"(got data_parallel={config.data_parallel}). "
            "ZeRO-3 shards parameters across DP ranks."
        )

    # ZeRO-3 currently only supports ring collectives for AllGather/ReduceScatter
    if config.optimizer_strategy == "zero3" and config.allreduce_op != "ring":
        errors.append(
            f"optimizer_strategy='zero3' currently requires allreduce_op='ring' "
            f"(got allreduce_op={config.allreduce_op!r}). "
            "Ring-based AllGather/ReduceScatter is the only implemented backend for ZeRO-3."
        )

    # ZeRO-2 also requires ring for reduce-scatter
    if config.optimizer_strategy == "zero2" and config.allreduce_op != "ring":
        errors.append(
            f"optimizer_strategy='zero2' currently requires allreduce_op='ring' "
            f"(got allreduce_op={config.allreduce_op!r}). "
            "Ring-based ReduceScatter is the only implemented backend for ZeRO-2."
        )

    return errors


def compile_execution_plan(
    *,
    job_id: str,
    topology: WorkerTopology | TopologyAssignment,
    parallel_config: ParallelConfig | None = None,
    micro_batch_size: int = 1,
    grad_accum_steps: int = 1,
    input_policy: InputShardingPolicy | None = None,
    pp_boundary_semantics: PPBoundarySemantics = PPBoundarySemantics.TP_SHARDED,
    metadata: dict[str, Any] | None = None,
) -> ExecutionPlan:
    """Compile an execution plan from topology and configuration.

    This function validates all inputs and produces an immutable ExecutionPlan
    that the training runtime can execute without making policy decisions.

    Args:
        job_id: Unique job identifier.
        topology: Worker topology (WorkerTopology or hub TopologyAssignment).
        parallel_config: Parallelism config (extracted from topology if not provided).
        micro_batch_size: Size of each micro-batch.
        grad_accum_steps: Number of gradient accumulation steps.
        input_policy: Input sharding policy. If None, uses parallel_config's policy
            or DEFAULT_INPUT_POLICY.
        pp_boundary_semantics: How activations are handled at PP boundaries.
        metadata: Optional metadata to include in the plan.

    Returns:
        Compiled ExecutionPlan.

    Raises:
        ConfigurationError: If validation fails.

    Example:
        >>> from distensor.training.compiler import compile_execution_plan
        >>> plan = compile_execution_plan(
        ...     job_id="train-001",
        ...     topology=topology,
        ...     micro_batch_size=4,
        ... )
        >>> print(plan)
        ExecutionPlan(job='train-001', DP=2, TP=2, PP=2, schedule='1f1b', micro_batch=4)
    """
    # Convert TopologyAssignment to WorkerTopology if needed
    worker_topology: WorkerTopology
    if hasattr(topology, "positions") and hasattr(topology, "job_id"):
        # It's a TopologyAssignment
        from distensor.hub.registry.topology import TopologyAssignment

        if isinstance(topology, TopologyAssignment):
            worker_topology = topology_from_assignment(topology)
        else:
            worker_topology = topology  # type: ignore[assignment]
    else:
        worker_topology = topology  # type: ignore[assignment]

    # Extract parallel_config from topology if not provided
    if parallel_config is None:
        parallel_config = worker_topology.parallel_config

    # Validate topology
    topo_errors = _validate_topology(worker_topology)
    if topo_errors:
        raise ConfigurationError(
            "Topology validation failed",
            {"errors": topo_errors},
        )

    # Determine input policy
    resolved_policy = input_policy
    if resolved_policy is None:
        resolved_policy = parallel_config.get_input_policy()

    # Validate input policy
    policy_errors = _validate_input_policy(resolved_policy)
    if policy_errors:
        raise ConfigurationError(
            "Input sharding policy validation failed",
            {"errors": policy_errors},
        )

    # Validate algorithm selections
    algo_errors = _validate_algorithms(parallel_config)
    if algo_errors:
        raise ConfigurationError(
            "Algorithm selection validation failed",
            {"errors": algo_errors},
        )

    # Validate cross-constraints between algorithms and parallelism
    cross_errors = _validate_cross_constraints(parallel_config)
    if cross_errors:
        raise ConfigurationError(
            "Algorithm cross-constraint validation failed",
            {"errors": cross_errors},
        )

    # Build algorithm selection from parallel_config
    algorithms = AlgorithmSelection(
        pipeline_schedule=parallel_config.pipeline_schedule,
        optimizer_strategy=parallel_config.optimizer_strategy,
        allreduce_algorithm=parallel_config.allreduce_op,
    )

    # Build invariants
    invariants = PlanInvariants(
        pp_boundary_semantics=pp_boundary_semantics,
        last_stage_loss_replicated=True,  # Always true for now
        dp_splits_data=True,  # Always true (correct DP semantics)
    )

    plan = ExecutionPlan(
        job_id=job_id,
        topology=worker_topology,
        algorithms=algorithms,
        input_policy=resolved_policy,
        invariants=invariants,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        metadata=metadata or {},
    )

    logger.info(f"Compiled execution plan: {plan}")
    logger.debug(f"Plan details: {plan.to_dict()}")

    return plan
