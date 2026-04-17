"""Registry for 4D parallelism topology assignments."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class NodePosition:
    """Position of a node in the 4D parallelism grid.

    Attributes:
        node_id: The node's identifier.
        dp_rank: Data parallel rank.
        tp_rank: Tensor parallel rank.
        pp_stage: Pipeline parallel stage.
        sp_rank: Sequence parallel rank (if applicable).

    Example:
        >>> from distensor.hub import NodePosition
        >>> pos = NodePosition(node_id="n1", dp_rank=0, tp_rank=1, pp_stage=0)
        >>> pos.tp_rank
        1
    """

    node_id: str
    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0
    sp_rank: int = 0
    public_endpoint: str = ""


@dataclass
class TopologyAssignment:
    """Complete topology assignment for a job.

    Attributes:
        job_id: The job this assignment is for.
        dp_degree: Data parallel degree.
        tp_degree: Tensor parallel degree.
        pp_degree: Pipeline parallel degree.
        sp_degree: Sequence parallel degree.
        positions: Node position assignments.

    Example:
        >>> from distensor.hub import NodePosition, TopologyAssignment
        >>> assignment = TopologyAssignment(
        ...     job_id="job-1",
        ...     dp_degree=1,
        ...     tp_degree=2,
        ...     pp_degree=1,
        ...     positions=[
        ...         NodePosition(node_id="n1", dp_rank=0, tp_rank=0, pp_stage=0),
        ...         NodePosition(node_id="n2", dp_rank=0, tp_rank=1, pp_stage=0),
        ...     ],
        ... )
        >>> assignment.total_nodes
        2
    """

    job_id: str
    dp_degree: int = 1
    tp_degree: int = 1
    pp_degree: int = 1
    sp_degree: int = 1
    positions: list[NodePosition] = field(default_factory=list)

    @property
    def total_nodes(self) -> int:
        """Total nodes required."""
        return self.dp_degree * self.tp_degree * self.pp_degree * self.sp_degree

    def get_node_at(
        self,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
        sp_rank: int = 0,
    ) -> str | None:
        """Get node ID at a specific position."""
        for pos in self.positions:
            if (
                pos.dp_rank == dp_rank
                and pos.tp_rank == tp_rank
                and pos.pp_stage == pp_stage
                and pos.sp_rank == sp_rank
            ):
                return pos.node_id
        return None

    def get_tp_group(self, dp_rank: int, pp_stage: int) -> list[str]:
        """Get node IDs in a tensor parallel group."""
        return [
            pos.node_id
            for pos in self.positions
            if pos.dp_rank == dp_rank and pos.pp_stage == pp_stage
        ]

    def get_dp_group(self, tp_rank: int, pp_stage: int) -> list[str]:
        """Get node IDs in a data parallel group."""
        return [
            pos.node_id
            for pos in self.positions
            if pos.tp_rank == tp_rank and pos.pp_stage == pp_stage
        ]

    def get_pp_group(self, dp_rank: int, tp_rank: int) -> list[str]:
        """Get node IDs in a pipeline parallel group (ordered by stage)."""
        nodes = [pos for pos in self.positions if pos.dp_rank == dp_rank and pos.tp_rank == tp_rank]
        nodes.sort(key=lambda p: p.pp_stage)
        return [n.node_id for n in nodes]


def format_topology_assignment(
    *,
    job_id: str,
    assignment: TopologyAssignment,
    node_endpoints: dict[str, str] | None = None,
) -> str:
    """Format a topology assignment for human-readable logs.

    Args:
        job_id: Job identifier.
        assignment: The topology assignment.
        node_endpoints: Optional mapping from node_id to compute endpoint (host:port).

    Returns:
        Human-readable, multi-line summary.
    """
    endpoints = node_endpoints or {}
    lines: list[str] = []
    lines.append("Assigned topology:")
    lines.append(
        f"  job_id={job_id} DP={assignment.dp_degree} TP={assignment.tp_degree} PP={assignment.pp_degree}"
    )
    lines.append("  workers:")
    for pos in sorted(
        assignment.positions,
        key=lambda p: (p.dp_rank, p.pp_stage, p.tp_rank, p.node_id),
    ):
        compute_ep = endpoints.get(pos.node_id, "")
        p2p_ep = _infer_p2p_endpoint(compute_ep) if compute_ep else ""
        suffix = ""
        if compute_ep or p2p_ep:
            suffix = f" compute={compute_ep or 'unknown'} p2p={p2p_ep or 'unknown'}"
        lines.append(
            f"    - {pos.node_id}: dp={pos.dp_rank} tp={pos.tp_rank} pp={pos.pp_stage}{suffix}"
        )
    return "\n".join(lines)


def format_dp_replicas(assignment: TopologyAssignment) -> str:
    """Format per-dp replica worker membership for logs."""
    lines: list[str] = []
    lines.append("DP replicas:")
    for dp_rank in range(assignment.dp_degree):
        lines.append(f"  dp_rank={dp_rank}:")
        for pp_stage in range(assignment.pp_degree):
            workers = [
                p for p in assignment.positions if p.dp_rank == dp_rank and p.pp_stage == pp_stage
            ]
            workers.sort(key=lambda p: p.tp_rank)
            mapping = ", ".join([f"tp{p.tp_rank}={p.node_id}" for p in workers])
            lines.append(f"    pp_stage={pp_stage}: {mapping}")
    return "\n".join(lines)


def _infer_p2p_endpoint(compute_endpoint: str) -> str:
    """Infer a default P2P endpoint from a compute endpoint.

    This is a best-effort helper for logging and legacy callers that only store
    the compute endpoint. When compute endpoint uses the default worker gRPC
    port 50052, this infers P2P port 50053 on the same host.
    """
    if not compute_endpoint:
        return ""
    if ":50052" in compute_endpoint:
        return compute_endpoint.replace(":50052", ":50053")
    # Fall back to same host with default p2p port.
    host = compute_endpoint.rsplit(":", 1)[0]
    return f"{host}:50053"


class TopologyRegistry:
    """Registry for topology assignments.

    Example:
        >>> from distensor.hub import TopologyRegistry
        >>> registry = TopologyRegistry()
        >>> assignment = registry.assign(
        ...     job_id="job-1",
        ...     node_ids=["n1", "n2"],
        ...     dp_degree=1,
        ...     tp_degree=2,
        ...     pp_degree=1,
        ... )
        >>> assignment.get_tp_group(dp_rank=0, pp_stage=0)
        ['n1', 'n2']
    """

    def __init__(self) -> None:
        self._assignments: dict[str, TopologyAssignment] = {}
        self._lock = threading.RLock()

    def assign(
        self,
        job_id: str,
        node_ids: list[str],
        dp_degree: int = 1,
        tp_degree: int = 1,
        pp_degree: int = 1,
        sp_degree: int = 1,
    ) -> TopologyAssignment:
        """Create a topology assignment for a job.

        Delegates to ``distensor.core.topology.decompose_rank`` so the hub
        shares a single rank formula with the trainer/worker side and the
        cloud AllocationService (ADR-0007). Index order: SP fastest, then
        TP, then PP, then DP.

        Args:
            job_id: Job identifier.
            node_ids: List of node IDs to assign.
            dp_degree: Data parallel degree.
            tp_degree: Tensor parallel degree.
            pp_degree: Pipeline parallel degree.
            sp_degree: Sequence parallel degree.

        Returns:
            The topology assignment.

        Raises:
            ValueError: If not enough nodes provided.
        """
        from distensor.core.topology import decompose_rank

        required = dp_degree * tp_degree * pp_degree * sp_degree
        if len(node_ids) < required:
            raise ValueError(f"Need {required} nodes for topology, got {len(node_ids)}")

        positions = []
        for idx in range(required):
            dp_rank, pp_rank, tp_rank, sp_rank = decompose_rank(
                idx, dp=dp_degree, tp=tp_degree, pp=pp_degree, sp=sp_degree
            )
            positions.append(
                NodePosition(
                    node_id=node_ids[idx],
                    dp_rank=dp_rank,
                    tp_rank=tp_rank,
                    pp_stage=pp_rank,
                    sp_rank=sp_rank,
                )
            )

        assignment = TopologyAssignment(
            job_id=job_id,
            dp_degree=dp_degree,
            tp_degree=tp_degree,
            pp_degree=pp_degree,
            sp_degree=sp_degree,
            positions=positions,
        )

        with self._lock:
            self._assignments[job_id] = assignment

        return assignment

    def get(self, job_id: str) -> TopologyAssignment | None:
        """Get topology assignment for a job."""
        with self._lock:
            return self._assignments.get(job_id)

    def remove(self, job_id: str) -> bool:
        """Remove topology assignment.

        Returns:
            True if assignment existed, False otherwise.
        """
        with self._lock:
            return self._assignments.pop(job_id, None) is not None

    def get_node_position(self, job_id: str, node_id: str) -> NodePosition | None:
        """Get a node's position in a job's topology."""
        assignment = self.get(job_id)
        if assignment is None:
            return None
        for pos in assignment.positions:
            if pos.node_id == node_id:
                return pos
        return None

    def assign_with_placement(
        self,
        job_id: str,
        node_ids: list[str],
        dp_degree: int = 1,
        tp_degree: int = 1,
        pp_degree: int = 1,
        sp_degree: int = 1,
    ) -> TopologyAssignment:
        """Create a topology assignment using explicit node ordering.

        Unlike `assign()`, this method uses the node_ids list in the exact order
        provided, enabling topology-aware placement from a planner.

        The node_ids are consumed in this order:

        - For each DP replica (dp_rank 0 to dp_degree-1):

          - For each PP stage (pp_stage 0 to pp_degree-1):

            - For each TP rank (tp_rank 0 to tp_degree-1):

              - For each SP rank (sp_rank 0 to sp_degree-1):

                - Assign next node from node_ids

        This matches the planner's PlacementMapping.node_order format where
        TP groups are contiguous, enabling homogeneous TP/PP groups.

        Args:
            job_id: Job identifier.
            node_ids: Pre-ordered list of node IDs from planner.
            dp_degree: Data parallel degree.
            tp_degree: Tensor parallel degree.
            pp_degree: Pipeline parallel degree.
            sp_degree: Sequence parallel degree.

        Returns:
            The topology assignment.

        Raises:
            ValueError: If not enough nodes provided.
        """
        required = dp_degree * tp_degree * pp_degree * sp_degree
        if len(node_ids) < required:
            raise ValueError(f"Need {required} nodes for topology, got {len(node_ids)}")

        positions = []
        idx = 0

        # Consume nodes in DP-outer, PP, TP, SP-inner order
        # This matches PlacementMapping where each DP replica's TP/PP group
        # is contiguous in node_order
        for dp in range(dp_degree):
            for pp in range(pp_degree):
                for tp in range(tp_degree):
                    for sp in range(sp_degree):
                        positions.append(
                            NodePosition(
                                node_id=node_ids[idx],
                                dp_rank=dp,
                                tp_rank=tp,
                                pp_stage=pp,
                                sp_rank=sp,
                            )
                        )
                        idx += 1

        assignment = TopologyAssignment(
            job_id=job_id,
            dp_degree=dp_degree,
            tp_degree=tp_degree,
            pp_degree=pp_degree,
            sp_degree=sp_degree,
            positions=positions,
        )

        with self._lock:
            self._assignments[job_id] = assignment

        return assignment
