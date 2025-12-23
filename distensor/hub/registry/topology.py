"""Registry for 4D parallelism topology assignments."""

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
    """

    node_id: str
    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0
    sp_rank: int = 0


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


class TopologyRegistry:
    """Registry for topology assignments."""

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

        Assigns nodes to positions in the 4D grid in order:
        - Outermost: DP
        - Then: PP
        - Then: TP
        - Innermost: SP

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
        required = dp_degree * tp_degree * pp_degree * sp_degree
        if len(node_ids) < required:
            raise ValueError(f"Need {required} nodes for topology, got {len(node_ids)}")

        positions = []
        idx = 0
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
