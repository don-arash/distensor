"""Mesh-aware parallel configuration planner.

Derives DP/TP/PP and placement from mesh inventory and model specs.
Balances across all nodes, prefers homogeneous TP/PP groups, and emits
batch-size recommendations.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from distensor.hub.config import NodeInfo

logger = logging.getLogger(__name__)

# Memory multipliers for optimizer strategies (relative to model params memory)
_OPTIMIZER_MEMORY_MULTIPLIERS: dict[str, float] = {
    "dp": 4.0,  # params + grads + optimizer states (Adam: 2x for m, v)
    "zero1": 2.5,  # optimizer states sharded
    "zero2": 1.5,  # grads + optimizer states sharded
    "zero3": 0.5,  # everything sharded
}

# Bytes per parameter for common dtypes
_DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "float32": 4,
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
}

# Safety margin for memory estimation (20% buffer)
_MEMORY_SAFETY_MARGIN = 0.8


@dataclass(frozen=True)
class ModelSpecs:
    """Model specifications for memory estimation.

    Attributes:
        num_params: Total number of parameters in the model.
        dtype: Data type for parameters (fp32, fp16, bf16).
        optimizer_strategy: Optimizer/state distribution (dp, zero1, zero2, zero3).
        activation_checkpointing: Whether activation checkpointing is enabled.
        hidden_size: Hidden dimension size (for activation estimation).
        num_layers: Number of layers (for PP stage estimation).
        sequence_length: Maximum sequence length (for activation estimation).

    Example:
        >>> from distensor.hub import ModelSpecs
        >>> specs = ModelSpecs(num_params=7_000_000_000, dtype="bf16")
        >>> specs.optimizer_strategy
        'dp'
    """

    num_params: int
    dtype: str = "bf16"
    optimizer_strategy: str = "dp"
    activation_checkpointing: bool = False
    hidden_size: int = 4096
    num_layers: int = 32
    sequence_length: int = 2048

    def __post_init__(self) -> None:
        if self.num_params < 1:
            raise ConfigurationError(
                "num_params must be >= 1",
                {"num_params": self.num_params},
            )
        if self.dtype not in _DTYPE_BYTES:
            raise ConfigurationError(
                f"dtype must be one of {list(_DTYPE_BYTES.keys())}, got {self.dtype!r}",
                {"dtype": self.dtype},
            )
        if self.optimizer_strategy not in _OPTIMIZER_MEMORY_MULTIPLIERS:
            raise ConfigurationError(
                f"optimizer_strategy must be one of {list(_OPTIMIZER_MEMORY_MULTIPLIERS.keys())}",
                {"optimizer_strategy": self.optimizer_strategy},
            )


@dataclass
class PlacementMapping:
    """Explicit placement mapping for topology assignment.

    Maps (dp_rank, tp_rank, pp_stage) positions to specific node IDs,
    enabling topology-aware assignment beyond sequential ordering.

    Attributes:
        node_order: Ordered list of node IDs for sequential assignment.
        device_groups: Mapping from device type to list of node IDs.
        tp_group_assignments: Optional explicit TP group node assignments.

    Example:
        >>> from distensor.hub import PlacementMapping
        >>> mapping = PlacementMapping(node_order=["n1", "n2"])
        >>> mapping.to_dict()["node_order"]
        ['n1', 'n2']
    """

    node_order: list[str] = field(default_factory=list)
    device_groups: dict[str, list[str]] = field(default_factory=dict)
    tp_group_assignments: list[list[str]] | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize to dict for logging."""
        return {
            "node_order": self.node_order,
            "device_groups": self.device_groups,
            "tp_group_assignments": self.tp_group_assignments,
        }


@dataclass
class BatchRecommendation:
    """Batch size recommendation from the planner.

    Attributes:
        micro_batch_size: Recommended micro-batch size per rank.
        grad_accum_steps: Recommended gradient accumulation steps.
        global_batch_size: Resulting global batch size.
        max_micro_batch: Maximum micro-batch that fits in memory.
        reasoning: Human-readable explanation.

    Example:
        >>> from distensor.hub import BatchRecommendation
        >>> rec = BatchRecommendation(
        ...     micro_batch_size=2,
        ...     grad_accum_steps=4,
        ...     global_batch_size=16,
        ...     max_micro_batch=4,
        ...     reasoning="Fits in memory",
        ... )
        >>> rec.global_batch_size
        16
    """

    micro_batch_size: int
    grad_accum_steps: int
    global_batch_size: int
    max_micro_batch: int
    reasoning: str

    def to_dict(self) -> dict[str, object]:
        """Serialize to dict for logging."""
        return {
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum_steps,
            "global_batch_size": self.global_batch_size,
            "max_micro_batch": self.max_micro_batch,
            "reasoning": self.reasoning,
        }


@dataclass
class PlannerResult:
    """Result from the mesh planner.

    Attributes:
        parallel_config: Derived parallelism configuration.
        placement: Placement mapping for topology assignment.
        batch_recommendation: Batch size recommendation.
        memory_per_rank_gb: Estimated memory per rank in GB.
        feasible: Whether the plan is feasible.
        issues: List of issues or warnings.

    Example:
        >>> from distensor.core.config import ParallelConfig
        >>> from distensor.hub import BatchRecommendation, PlacementMapping, PlannerResult
        >>> result = PlannerResult(
        ...     parallel_config=ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1),
        ...     placement=PlacementMapping(node_order=["n1", "n2"]),
        ...     batch_recommendation=BatchRecommendation(
        ...         micro_batch_size=1,
        ...         grad_accum_steps=1,
        ...         global_batch_size=2,
        ...         max_micro_batch=2,
        ...         reasoning="Fits in memory",
        ...     ),
        ...     memory_per_rank_gb=12.0,
        ... )
        >>> result.feasible
        True
    """

    parallel_config: ParallelConfig
    placement: PlacementMapping
    batch_recommendation: BatchRecommendation
    memory_per_rank_gb: float
    feasible: bool = True
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Serialize to dict for logging."""
        return {
            "parallel_config": self.parallel_config.to_dict(),
            "placement": self.placement.to_dict(),
            "batch_recommendation": self.batch_recommendation.to_dict(),
            "memory_per_rank_gb": self.memory_per_rank_gb,
            "feasible": self.feasible,
            "issues": self.issues,
        }

    def to_allocation_constraints(
        self,
        *,
        compute_backends: list[str] | None = None,
        regions: list[str] | None = None,
        min_trust_score: float = 0.5,
        lease_duration_seconds: int = 3600,
        memory_headroom: float = 1.2,
    ) -> dict[str, object]:
        """Build allocation constraints from planner result.

        Derives worker requirements from the planned configuration:
        - worker_count from total_workers
        - min_gpu_memory_gb from memory_per_rank (with headroom)
        - tp_degree, pp_degree from parallel_config

        Args:
            compute_backends: Acceptable backends (None = any).
            regions: Acceptable regions (None = any).
            min_trust_score: Minimum trust score (0.0-1.0).
            lease_duration_seconds: Lease TTL.
            memory_headroom: Multiplier for memory requirement (default 1.2 = 20% headroom).

        Returns:
            Dict suitable for AllocationConstraints initialization.
        """
        return {
            "worker_count": self.parallel_config.total_workers,
            "compute_backends": compute_backends,
            "regions": regions,
            "min_gpu_memory_gb": self.memory_per_rank_gb * memory_headroom,
            "min_trust_score": min_trust_score,
            "lease_duration_seconds": lease_duration_seconds,
            "tp_degree": self.parallel_config.tensor_parallel,
            "pp_degree": self.parallel_config.pipeline_parallel,
        }


def _get_divisors(n: int) -> list[int]:
    """Get all divisors of n in ascending order."""
    divisors = []
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            divisors.append(i)
            if i != n // i:
                divisors.append(n // i)
    return sorted(divisors)


def _estimate_memory_per_rank_gb(
    model_specs: ModelSpecs,
    tp_degree: int,
    pp_degree: int,
    dp_degree: int,
    micro_batch_size: int = 1,
) -> float:
    """Estimate memory required per rank in GB.

    Memory components:
    1. Model parameters (sharded by TP and PP)
    2. Optimizer states (scaled by strategy)
    3. Activations (scaled by micro-batch, reduced by checkpointing)

    Args:
        model_specs: Model specifications.
        tp_degree: Tensor parallel degree.
        pp_degree: Pipeline parallel degree.
        dp_degree: Data parallel degree.
        micro_batch_size: Micro-batch size for activation estimation.

    Returns:
        Estimated memory in GB.
    """
    bytes_per_param = _DTYPE_BYTES[model_specs.dtype]
    optimizer_mult = _OPTIMIZER_MEMORY_MULTIPLIERS[model_specs.optimizer_strategy]

    # ZeRO-3 shards across DP, others don't
    dp_shard = dp_degree if model_specs.optimizer_strategy == "zero3" else 1

    # Parameters per rank (sharded by TP, PP, and potentially DP for ZeRO-3)
    params_per_rank = model_specs.num_params / (tp_degree * pp_degree * dp_shard)

    # Parameter memory in bytes
    param_memory = params_per_rank * bytes_per_param

    # Optimizer state memory (fp32 optimizer states even for bf16 params)
    optimizer_memory = params_per_rank * 4 * (optimizer_mult - 1)

    # Activation memory estimation (simplified)
    # Activations scale with batch_size * seq_len * hidden_size
    activation_bytes = (
        micro_batch_size
        * model_specs.sequence_length
        * model_specs.hidden_size
        * bytes_per_param
    )

    # PP stages hold activations for their layers only
    layers_per_stage = model_specs.num_layers / pp_degree
    activation_memory = activation_bytes * layers_per_stage

    # TP reduces activation memory proportionally
    activation_memory /= tp_degree

    # Activation checkpointing reduces activation memory significantly
    if model_specs.activation_checkpointing:
        activation_memory *= 0.3  # ~70% reduction

    total_bytes = param_memory + optimizer_memory + activation_memory

    return total_bytes / (1024**3)  # Convert to GB


def _group_nodes_by_device(nodes: list[NodeInfo]) -> dict[str, list[NodeInfo]]:
    """Group nodes by device type (gpu_type or compute_backend)."""
    groups: dict[str, list[NodeInfo]] = {}
    for node in nodes:
        # Use gpu_type if meaningful, else compute_backend
        device_key = node.gpu_type if node.gpu_type != "unknown" else node.compute_backend
        if device_key not in groups:
            groups[device_key] = []
        groups[device_key].append(node)
    return groups


def _sort_nodes_by_capability(nodes: list[NodeInfo]) -> list[NodeInfo]:
    """Sort nodes by capability (higher memory first, then by device type)."""
    return sorted(nodes, key=lambda n: (-n.gpu_memory_gb, n.gpu_type, n.node_id))


def _build_placement(
    nodes: list[NodeInfo],
    tp_degree: int,
    pp_degree: int,
    dp_degree: int,
) -> PlacementMapping:
    """Build placement mapping preferring homogeneous TP/PP groups.

    Strategy:
    1. Group nodes by device type.
    2. Try to form TP groups from same device type.
    3. If not possible, mix devices but keep TP groups together.
    4. Distribute DP replicas across all nodes.

    Args:
        nodes: Available nodes.
        tp_degree: Tensor parallel degree.
        pp_degree: Pipeline parallel degree.
        dp_degree: Data parallel degree.

    Returns:
        PlacementMapping with ordered node list.
    """
    total_needed = tp_degree * pp_degree * dp_degree

    if len(nodes) < total_needed:
        raise ConfigurationError(
            f"Not enough nodes: need {total_needed}, have {len(nodes)}",
            {"needed": total_needed, "available": len(nodes)},
        )

    # Group by device type
    device_groups = _group_nodes_by_device(nodes)

    # Sort groups by total memory (prefer higher-memory device types)
    sorted_device_types = sorted(
        device_groups.keys(),
        key=lambda dt: sum(n.gpu_memory_gb for n in device_groups[dt]),
        reverse=True,
    )

    # Try to form homogeneous TP/PP groups
    tp_group_size = tp_degree * pp_degree  # Nodes per DP replica
    node_order: list[str] = []
    tp_group_assignments: list[list[str]] = []
    used_nodes: set[str] = set()

    # First pass: form homogeneous groups where possible
    for device_type in sorted_device_types:
        available = [n for n in device_groups[device_type] if n.node_id not in used_nodes]
        available = _sort_nodes_by_capability(available)

        while len(available) >= tp_group_size and len(node_order) < total_needed:
            # Take one DP replica worth of nodes from this device type
            group_nodes = available[:tp_group_size]
            group_ids = [n.node_id for n in group_nodes]

            node_order.extend(group_ids)
            tp_group_assignments.append(group_ids)
            used_nodes.update(group_ids)

            available = available[tp_group_size:]

    # Second pass: fill remaining with mixed groups if needed
    if len(node_order) < total_needed:
        remaining = [n for n in nodes if n.node_id not in used_nodes]
        remaining = _sort_nodes_by_capability(remaining)

        while len(node_order) < total_needed and remaining:
            needed = min(tp_group_size, total_needed - len(node_order))
            if len(remaining) < needed:
                break

            group_nodes = remaining[:needed]
            group_ids = [n.node_id for n in group_nodes]

            node_order.extend(group_ids)
            tp_group_assignments.append(group_ids)

            remaining = remaining[needed:]

    # Build device groups for the result
    result_device_groups: dict[str, list[str]] = {}
    for device_type, group_nodes in device_groups.items():
        result_device_groups[device_type] = [n.node_id for n in group_nodes]

    return PlacementMapping(
        node_order=node_order,
        device_groups=result_device_groups,
        tp_group_assignments=tp_group_assignments if tp_group_assignments else None,
    )


def _find_max_micro_batch(
    model_specs: ModelSpecs,
    tp_degree: int,
    pp_degree: int,
    dp_degree: int,
    min_memory_gb: float,
) -> int:
    """Find maximum micro-batch size that fits in available memory.

    Binary search for the largest micro-batch that keeps memory under limit.

    Args:
        model_specs: Model specifications.
        tp_degree: Tensor parallel degree.
        pp_degree: Pipeline parallel degree.
        dp_degree: Data parallel degree.
        min_memory_gb: Minimum memory available across all nodes.

    Returns:
        Maximum feasible micro-batch size (at least 1).
    """
    usable_memory = min_memory_gb * _MEMORY_SAFETY_MARGIN

    # Binary search for max micro-batch
    lo, hi = 1, 256
    result = 1

    while lo <= hi:
        mid = (lo + hi) // 2
        mem = _estimate_memory_per_rank_gb(model_specs, tp_degree, pp_degree, dp_degree, mid)

        if mem <= usable_memory:
            result = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return result


def plan_parallelism(
    nodes: list[NodeInfo],
    model_specs: ModelSpecs,
    target_global_batch: int | None = None,
    min_tp_degree: int = 1,
    min_pp_degree: int = 1,
    max_tp_degree: int | None = None,
    max_pp_degree: int | None = None,
) -> PlannerResult:
    """Plan parallelism configuration from mesh inventory and model specs.

    Derives DP/TP/PP that:
    - Uses all available nodes
    - Fits within memory constraints
    - Prefers homogeneous TP/PP groups
    - Recommends achievable batch size

    Args:
        nodes: Available nodes with memory info.
        model_specs: Model specifications.
        target_global_batch: Optional target global batch size.
        min_tp_degree: Minimum tensor parallel degree.
        min_pp_degree: Minimum pipeline parallel degree.
        max_tp_degree: Maximum tensor parallel degree.
        max_pp_degree: Maximum pipeline parallel degree.

    Returns:
        PlannerResult with configuration, placement, and batch recommendation.

    Raises:
        ConfigurationError: If no feasible configuration exists.

    Example:
        >>> from distensor.hub import ModelSpecs, NodeInfo, plan_parallelism
        >>> nodes = [
        ...     NodeInfo(node_id="n1", endpoint="localhost:50060", gpu_memory_gb=40.0),
        ...     NodeInfo(node_id="n2", endpoint="localhost:50061", gpu_memory_gb=40.0),
        ... ]
        >>> specs = ModelSpecs(num_params=1_000_000_000, dtype="bf16")
        >>> result = plan_parallelism(nodes, specs)
        >>> result.parallel_config.total_workers
        2
    """
    n_nodes = len(nodes)

    if n_nodes < 1:
        raise ConfigurationError("No nodes available", {"n_nodes": 0})

    # Find minimum memory across all nodes
    min_memory_gb = min(n.gpu_memory_gb for n in nodes) if nodes else 0.0

    if min_memory_gb <= 0:
        # Fallback for nodes without memory info
        min_memory_gb = 16.0
        logger.warning("Nodes missing memory info, assuming 16GB per node")

    # Set defaults for max degrees
    if max_tp_degree is None:
        max_tp_degree = n_nodes
    if max_pp_degree is None:
        max_pp_degree = n_nodes

    # Enumerate candidate configurations
    divisors = _get_divisors(n_nodes)
    candidates: list[tuple[int, int, int, float, int]] = []  # (dp, tp, pp, mem, max_batch)

    for tp in divisors:
        if tp < min_tp_degree or tp > max_tp_degree:
            continue

        remaining = n_nodes // tp
        pp_divisors = _get_divisors(remaining)

        for pp in pp_divisors:
            if pp < min_pp_degree or pp > max_pp_degree:
                continue

            dp = remaining // pp
            if dp < 1:
                continue

            # Validate DP * TP * PP == n_nodes
            if dp * tp * pp != n_nodes:
                continue

            # Estimate memory for this configuration
            mem = _estimate_memory_per_rank_gb(model_specs, tp, pp, dp, micro_batch_size=1)
            usable = min_memory_gb * _MEMORY_SAFETY_MARGIN

            if mem > usable:
                # Config doesn't fit even with micro_batch=1
                continue

            # Find max micro-batch for this config
            max_batch = _find_max_micro_batch(model_specs, tp, pp, dp, min_memory_gb)

            candidates.append((dp, tp, pp, mem, max_batch))

    if not candidates:
        raise ConfigurationError(
            "No feasible parallelism configuration found",
            {
                "n_nodes": n_nodes,
                "min_memory_gb": min_memory_gb,
                "model_params": model_specs.num_params,
                "dtype": model_specs.dtype,
                "optimizer_strategy": model_specs.optimizer_strategy,
            },
        )

    # Score candidates: prefer larger TP/PP (better for large models), then larger max_batch
    # For now, simple heuristic: maximize max_batch * dp (throughput proxy)
    candidates.sort(key=lambda c: (c[4] * c[0], c[1], c[2]), reverse=True)

    best_dp, best_tp, best_pp, best_mem, best_max_batch = candidates[0]

    # Build placement
    placement = _build_placement(nodes, best_tp, best_pp, best_dp)

    # Compute batch recommendation
    if target_global_batch is not None:
        # Try to hit target with micro_batch and grad_accum
        # global_batch = micro_batch * dp * grad_accum
        # Solve for micro_batch and grad_accum given dp

        # Try micro_batch from max down to 1
        chosen_micro = 0
        chosen_accum = 1
        achieved_batch = 0

        for micro in range(best_max_batch, 0, -1):
            if target_global_batch % (micro * best_dp) == 0:
                accum = target_global_batch // (micro * best_dp)
                if accum >= 1:
                    chosen_micro = micro
                    chosen_accum = accum
                    achieved_batch = micro * best_dp * accum
                    break

        if chosen_micro == 0:
            # Can't hit exact target, find closest
            chosen_micro = min(best_max_batch, max(1, target_global_batch // best_dp))
            chosen_accum = max(1, target_global_batch // (chosen_micro * best_dp))
            achieved_batch = chosen_micro * best_dp * chosen_accum

        if achieved_batch != target_global_batch:
            reasoning = (
                f"Target batch {target_global_batch} not achievable. "
                f"Closest: {achieved_batch} (micro={chosen_micro}, dp={best_dp}, accum={chosen_accum}). "
                f"Adjust target to a multiple of dp_degree={best_dp}."
            )
        else:
            reasoning = (
                f"Target batch {target_global_batch} achieved with "
                f"micro={chosen_micro}, dp={best_dp}, accum={chosen_accum}."
            )
    else:
        # No target: recommend best achievable
        chosen_micro = best_max_batch
        chosen_accum = 1
        achieved_batch = chosen_micro * best_dp
        reasoning = (
            f"Best achievable batch: {achieved_batch} "
            f"(micro={chosen_micro}, dp={best_dp}, accum={chosen_accum}, "
            f"max_micro={best_max_batch})."
        )

    batch_rec = BatchRecommendation(
        micro_batch_size=chosen_micro,
        grad_accum_steps=chosen_accum,
        global_batch_size=achieved_batch,
        max_micro_batch=best_max_batch,
        reasoning=reasoning,
    )

    config = ParallelConfig(
        data_parallel=best_dp,
        tensor_parallel=best_tp,
        pipeline_parallel=best_pp,
        optimizer_strategy=model_specs.optimizer_strategy,
    )

    issues: list[str] = []
    if target_global_batch is not None and achieved_batch != target_global_batch:
        issues.append(
            f"Target batch {target_global_batch} not exactly achievable. "
            f"Closest: {achieved_batch}."
        )

    logger.info(
        f"Planner selected DP={best_dp} TP={best_tp} PP={best_pp}, "
        f"mem={best_mem:.2f}GB/rank, max_micro={best_max_batch}, "
        f"global_batch={achieved_batch}"
    )

    return PlannerResult(
        parallel_config=config,
        placement=placement,
        batch_recommendation=batch_rec,
        memory_per_rank_gb=best_mem,
        feasible=True,
        issues=issues,
    )


def format_planner_result(result: PlannerResult) -> str:
    """Format planner result for human-readable logs.

    Args:
        result: Planner result.

    Returns:
        Multi-line formatted string.

    Example:
        >>> from distensor.hub import ModelSpecs, NodeInfo, format_planner_result, plan_parallelism
        >>> nodes = [NodeInfo(node_id="n1", endpoint="localhost:50060", gpu_memory_gb=40.0)]
        >>> specs = ModelSpecs(num_params=100_000_000, dtype="bf16")
        >>> output = format_planner_result(plan_parallelism(nodes, specs))
        >>> "Planner Result" in output
        True
    """
    lines = [
        "Planner Result:",
        f"  Parallel Config: DP={result.parallel_config.data_parallel}, "
        f"TP={result.parallel_config.tensor_parallel}, "
        f"PP={result.parallel_config.pipeline_parallel}",
        f"  Optimizer Strategy: {result.parallel_config.optimizer_strategy}",
        f"  Memory per Rank: {result.memory_per_rank_gb:.2f} GB",
        f"  Feasible: {result.feasible}",
        "  Batch Recommendation:",
        f"    Micro-batch: {result.batch_recommendation.micro_batch_size}",
        f"    Grad Accum: {result.batch_recommendation.grad_accum_steps}",
        f"    Global Batch: {result.batch_recommendation.global_batch_size}",
        f"    Max Micro-batch: {result.batch_recommendation.max_micro_batch}",
        f"    Reasoning: {result.batch_recommendation.reasoning}",
    ]

    if result.issues:
        lines.append("  Issues:")
        for issue in result.issues:
            lines.append(f"    - {issue}")

    if result.placement.tp_group_assignments:
        lines.append("  TP Group Assignments:")
        for i, group in enumerate(result.placement.tp_group_assignments):
            lines.append(f"    DP replica {i}: {group}")

    return "\n".join(lines)
