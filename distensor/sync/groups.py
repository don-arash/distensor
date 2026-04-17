"""Communication group definitions for distributed training.

Defines worker groupings for each parallelism dimension:
- TPGroup: Tensor parallel workers sharing shards
- PPStage: Pipeline parallel stage with adjacent connections
- DPGroup: Data parallel replicas for gradient sync
- WorkerTopology: Complete 4D worker assignment mapping
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from distensor.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from distensor.core.config import ParallelConfig


@dataclass(frozen=True)
class WorkerPosition:
    """Position of a worker in the 4D parallelism grid.

    Attributes:
        worker_id: Unique identifier for the worker
        dp_rank: Data parallel rank (0 to DP-1)
        tp_rank: Tensor parallel rank (0 to TP-1)
        pp_stage: Pipeline parallel stage (0 to PP-1)
    """

    worker_id: str
    dp_rank: int
    tp_rank: int
    pp_stage: int

    def __post_init__(self) -> None:
        """Validate position values are non-negative."""
        if self.dp_rank < 0:
            raise ConfigurationError(
                f"dp_rank must be non-negative, got {self.dp_rank}",
                {"dp_rank": self.dp_rank},
            )
        if self.tp_rank < 0:
            raise ConfigurationError(
                f"tp_rank must be non-negative, got {self.tp_rank}",
                {"tp_rank": self.tp_rank},
            )
        if self.pp_stage < 0:
            raise ConfigurationError(
                f"pp_stage must be non-negative, got {self.pp_stage}",
                {"pp_stage": self.pp_stage},
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "worker_id": self.worker_id,
            "dp_rank": self.dp_rank,
            "tp_rank": self.tp_rank,
            "pp_stage": self.pp_stage,
        }


@dataclass
class TPGroup:
    """Tensor parallel group - workers sharing tensor shards.

    Workers in a TP group perform AllReduce during forward/backward passes
    for row-parallel layers. Typically 2-8 workers with low-latency interconnect.

    Attributes:
        dp_rank: Data parallel rank this group belongs to
        pp_stage: Pipeline stage this group belongs to
        workers: Workers in this TP group, ordered by tp_rank
    """

    dp_rank: int
    pp_stage: int
    workers: tuple[WorkerPosition, ...] = field(default_factory=tuple)

    @property
    def size(self) -> int:
        """Number of workers in this TP group."""
        return len(self.workers)

    @property
    def worker_ids(self) -> list[str]:
        """Worker IDs in TP rank order."""
        return [w.worker_id for w in self.workers]

    def get_worker_by_rank(self, tp_rank: int) -> WorkerPosition | None:
        """Get worker at a specific TP rank."""
        for w in self.workers:
            if w.tp_rank == tp_rank:
                return w
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "dp_rank": self.dp_rank,
            "pp_stage": self.pp_stage,
            "workers": [w.to_dict() for w in self.workers],
            "size": self.size,
        }


@dataclass
class PPStage:
    """Pipeline parallel stage with connections to adjacent stages.

    Workers at a PP stage send activations forward and receive gradients backward.
    Uses P2P communication (not collective).

    Attributes:
        stage_id: Pipeline stage ID (0-indexed)
        dp_rank: Data parallel rank this stage belongs to
        workers: Workers at this stage (TP workers)
        prev_stage: Previous stage ID (None for first stage)
        next_stage: Next stage ID (None for last stage)
    """

    stage_id: int
    dp_rank: int
    workers: tuple[WorkerPosition, ...] = field(default_factory=tuple)
    prev_stage: int | None = None
    next_stage: int | None = None

    @property
    def is_first(self) -> bool:
        """Whether this is the first pipeline stage."""
        return self.prev_stage is None

    @property
    def is_last(self) -> bool:
        """Whether this is the last pipeline stage."""
        return self.next_stage is None

    @property
    def worker_ids(self) -> list[str]:
        """Worker IDs at this stage."""
        return [w.worker_id for w in self.workers]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stage_id": self.stage_id,
            "dp_rank": self.dp_rank,
            "workers": [w.to_dict() for w in self.workers],
            "prev_stage": self.prev_stage,
            "next_stage": self.next_stage,
        }


@dataclass
class DPGroup:
    """Data parallel group - replicas for gradient synchronization.

    Workers in a DP group perform AllReduce at optimizer.step() to
    synchronize gradients. This happens once per training step.

    Attributes:
        tp_rank: Tensor parallel rank this group corresponds to
        pp_stage: Pipeline stage this group corresponds to
        workers: Workers in this DP group, ordered by dp_rank
    """

    tp_rank: int
    pp_stage: int
    workers: tuple[WorkerPosition, ...] = field(default_factory=tuple)

    @property
    def size(self) -> int:
        """Number of DP replicas."""
        return len(self.workers)

    @property
    def worker_ids(self) -> list[str]:
        """Worker IDs in DP rank order."""
        return [w.worker_id for w in self.workers]

    def get_worker_by_rank(self, dp_rank: int) -> WorkerPosition | None:
        """Get worker at a specific DP rank."""
        for w in self.workers:
            if w.dp_rank == dp_rank:
                return w
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "tp_rank": self.tp_rank,
            "pp_stage": self.pp_stage,
            "workers": [w.to_dict() for w in self.workers],
            "size": self.size,
        }


@dataclass
class WorkerTopology:
    """Complete 4D worker assignment mapping.

    Maps worker IDs to their positions in the parallelism grid and provides
    access to communication groups.

    Attributes:
        parallel_config: The parallelism configuration
        positions: All worker positions
    """

    parallel_config: ParallelConfig
    positions: tuple[WorkerPosition, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Validate topology against parallel config."""
        expected = self.parallel_config.total_workers
        if len(self.positions) != expected:
            raise ConfigurationError(
                f"Expected {expected} workers, got {len(self.positions)}",
                {
                    "expected": expected,
                    "actual": len(self.positions),
                    "config": self.parallel_config.to_dict(),
                },
            )

    @classmethod
    def from_worker_ids(
        cls,
        worker_ids: list[str],
        parallel_config: ParallelConfig,
    ) -> WorkerTopology:
        """Create topology by assigning workers to positions.

        Delegates to ``distensor.core.topology.decompose_rank`` so the
        worker, hub, and cloud sides share one rank formula (ADR-0007).
        TP varies fastest in index order, then PP, then DP.

        Args:
            worker_ids: List of worker IDs (must match total_workers).
            parallel_config: Parallelism configuration.

        Returns:
            WorkerTopology with assigned positions.
        """
        from distensor.core.topology import decompose_rank

        expected = parallel_config.total_workers
        if len(worker_ids) != expected:
            raise ConfigurationError(
                f"Expected {expected} worker IDs, got {len(worker_ids)}",
                {"expected": expected, "actual": len(worker_ids)},
            )

        dp = parallel_config.data_parallel
        tp = parallel_config.tensor_parallel
        pp = parallel_config.pipeline_parallel

        positions = []
        for i, worker_id in enumerate(worker_ids):
            dp_rank, pp_rank, tp_rank, _sp = decompose_rank(i, dp=dp, tp=tp, pp=pp)
            positions.append(
                WorkerPosition(
                    worker_id=worker_id,
                    dp_rank=dp_rank,
                    tp_rank=tp_rank,
                    pp_stage=pp_rank,
                )
            )

        return cls(parallel_config=parallel_config, positions=tuple(positions))

    @property
    def num_workers(self) -> int:
        """Total number of workers."""
        return len(self.positions)

    def get_position(self, worker_id: str) -> WorkerPosition | None:
        """Get position for a worker ID."""
        for pos in self.positions:
            if pos.worker_id == worker_id:
                return pos
        return None

    def get_worker_at(
        self,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
    ) -> WorkerPosition | None:
        """Get worker at a specific position in the grid."""
        for pos in self.positions:
            if pos.dp_rank == dp_rank and pos.tp_rank == tp_rank and pos.pp_stage == pp_stage:
                return pos
        return None

    def get_dp_neighbors(
        self,
        *,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
        wrap: bool = True,
    ) -> tuple[WorkerPosition | None, WorkerPosition | None]:
        """Get left/right DP neighbors for a position.

        "DP neighbors" vary dp_rank and keep (tp_rank, pp_stage) fixed.

        Args:
            dp_rank: DP rank of the reference worker.
            tp_rank: TP rank of the reference worker.
            pp_stage: PP stage of the reference worker.
            wrap: If True, wrap around at the ends (ring neighbors). If False,
                return None at the boundaries.

        Returns:
            Tuple of (left_neighbor, right_neighbor) as WorkerPosition objects.
        """
        dp_degree = self.parallel_config.data_parallel
        if dp_degree <= 1:
            return (None, None)

        left_rank = (dp_rank - 1) % dp_degree if wrap else dp_rank - 1
        right_rank = (dp_rank + 1) % dp_degree if wrap else dp_rank + 1

        # Bounds check is redundant when wrap=True (modulo guarantees valid range)
        # but needed when wrap=False to return None at boundaries.
        left = (
            self.get_worker_at(dp_rank=left_rank, tp_rank=tp_rank, pp_stage=pp_stage)
            if 0 <= left_rank < dp_degree
            else None
        )
        right = (
            self.get_worker_at(dp_rank=right_rank, tp_rank=tp_rank, pp_stage=pp_stage)
            if 0 <= right_rank < dp_degree
            else None
        )
        return (left, right)

    def get_tp_neighbors(
        self,
        *,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
        wrap: bool = True,
    ) -> tuple[WorkerPosition | None, WorkerPosition | None]:
        """Get left/right TP neighbors for a position.

        "TP neighbors" vary tp_rank and keep (dp_rank, pp_stage) fixed.

        Args:
            dp_rank: DP rank of the reference worker.
            tp_rank: TP rank of the reference worker.
            pp_stage: PP stage of the reference worker.
            wrap: If True, wrap around at the ends (ring neighbors). If False,
                return None at the boundaries.

        Returns:
            Tuple of (left_neighbor, right_neighbor) as WorkerPosition objects.
        """
        tp_degree = self.parallel_config.tensor_parallel
        if tp_degree <= 1:
            return (None, None)

        left_rank = (tp_rank - 1) % tp_degree if wrap else tp_rank - 1
        right_rank = (tp_rank + 1) % tp_degree if wrap else tp_rank + 1

        # Bounds check is redundant when wrap=True (modulo guarantees valid range)
        # but needed when wrap=False to return None at boundaries.
        left = (
            self.get_worker_at(dp_rank=dp_rank, tp_rank=left_rank, pp_stage=pp_stage)
            if 0 <= left_rank < tp_degree
            else None
        )
        right = (
            self.get_worker_at(dp_rank=dp_rank, tp_rank=right_rank, pp_stage=pp_stage)
            if 0 <= right_rank < tp_degree
            else None
        )
        return (left, right)

    def get_pp_neighbors(
        self,
        *,
        dp_rank: int,
        tp_rank: int,
        pp_stage: int,
    ) -> tuple[WorkerPosition | None, WorkerPosition | None]:
        """Get left/right PP neighbors for a position.

        "PP neighbors" vary pp_stage and keep (dp_rank, tp_rank) fixed.
        PP is linear (no wrap): stage 0 has no left neighbor; last stage has
        no right neighbor.

        Args:
            dp_rank: DP rank of the reference worker.
            tp_rank: TP rank of the reference worker.
            pp_stage: PP stage of the reference worker.

        Returns:
            Tuple of (left_neighbor, right_neighbor) as WorkerPosition objects.
        """
        pp_degree = self.parallel_config.pipeline_parallel
        if pp_degree <= 1:
            return (None, None)

        left = (
            self.get_worker_at(dp_rank=dp_rank, tp_rank=tp_rank, pp_stage=pp_stage - 1)
            if pp_stage - 1 >= 0
            else None
        )
        right = (
            self.get_worker_at(dp_rank=dp_rank, tp_rank=tp_rank, pp_stage=pp_stage + 1)
            if pp_stage + 1 < pp_degree
            else None
        )
        return (left, right)

    def neighbors_for(
        self,
        worker_id: str,
        *,
        wrap_dp: bool = True,
        wrap_tp: bool = True,
    ) -> dict[str, Any]:
        """Get DP/TP/PP left/right neighbors for a worker.

        Args:
            worker_id: Worker identifier.
            wrap_dp: Whether DP neighbors wrap (ring).
            wrap_tp: Whether TP neighbors wrap (ring).

        Returns:
            Dict containing the worker position and neighbor worker IDs:
            {
              "position": {"worker_id": ..., "dp_rank": ..., "tp_rank": ..., "pp_stage": ...},
              "dp": {"left": <worker_id|None>, "right": <worker_id|None>},
              "tp": {"left": <worker_id|None>, "right": <worker_id|None>},
              "pp": {"left": <worker_id|None>, "right": <worker_id|None>},
            }
        """
        pos = self.get_position(worker_id)
        if pos is None:
            raise ConfigurationError("Worker not found in topology", {"worker_id": worker_id})

        dp_left, dp_right = self.get_dp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
            wrap=wrap_dp,
        )
        tp_left, tp_right = self.get_tp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
            wrap=wrap_tp,
        )
        pp_left, pp_right = self.get_pp_neighbors(
            dp_rank=pos.dp_rank,
            tp_rank=pos.tp_rank,
            pp_stage=pos.pp_stage,
        )

        return {
            "position": pos.to_dict(),
            "dp": {
                "left": dp_left.worker_id if dp_left else None,
                "right": dp_right.worker_id if dp_right else None,
            },
            "tp": {
                "left": tp_left.worker_id if tp_left else None,
                "right": tp_right.worker_id if tp_right else None,
            },
            "pp": {
                "left": pp_left.worker_id if pp_left else None,
                "right": pp_right.worker_id if pp_right else None,
            },
        }

    def get_tp_group(self, dp_rank: int, pp_stage: int) -> TPGroup:
        """Get TP group for a specific DP rank and PP stage.

        Args:
            dp_rank: Data parallel rank
            pp_stage: Pipeline stage

        Returns:
            TPGroup containing all TP workers at this position
        """
        workers = sorted(
            [pos for pos in self.positions if pos.dp_rank == dp_rank and pos.pp_stage == pp_stage],
            key=lambda p: p.tp_rank,
        )
        return TPGroup(
            dp_rank=dp_rank,
            pp_stage=pp_stage,
            workers=tuple(workers),
        )

    def get_pp_stage(self, dp_rank: int, stage_id: int) -> PPStage:
        """Get PP stage for a specific DP rank.

        Args:
            dp_rank: Data parallel rank
            stage_id: Pipeline stage ID

        Returns:
            PPStage with connections to adjacent stages
        """
        workers = sorted(
            [pos for pos in self.positions if pos.dp_rank == dp_rank and pos.pp_stage == stage_id],
            key=lambda p: p.tp_rank,
        )

        pp = self.parallel_config.pipeline_parallel
        prev_stage = stage_id - 1 if stage_id > 0 else None
        next_stage = stage_id + 1 if stage_id < pp - 1 else None

        return PPStage(
            stage_id=stage_id,
            dp_rank=dp_rank,
            workers=tuple(workers),
            prev_stage=prev_stage,
            next_stage=next_stage,
        )

    def get_dp_group(self, tp_rank: int, pp_stage: int) -> DPGroup:
        """Get DP group for a specific TP rank and PP stage.

        Args:
            tp_rank: Tensor parallel rank
            pp_stage: Pipeline stage

        Returns:
            DPGroup containing all DP replicas at this position
        """
        workers = sorted(
            [pos for pos in self.positions if pos.tp_rank == tp_rank and pos.pp_stage == pp_stage],
            key=lambda p: p.dp_rank,
        )
        return DPGroup(
            tp_rank=tp_rank,
            pp_stage=pp_stage,
            workers=tuple(workers),
        )

    def get_all_tp_groups(self) -> list[TPGroup]:
        """Get all TP groups in the topology."""
        groups = []
        dp = self.parallel_config.data_parallel
        pp = self.parallel_config.pipeline_parallel
        for dp_rank in range(dp):
            for pp_stage in range(pp):
                groups.append(self.get_tp_group(dp_rank, pp_stage))
        return groups

    def get_all_pp_stages(self) -> list[PPStage]:
        """Get all PP stages in the topology."""
        stages = []
        dp = self.parallel_config.data_parallel
        pp = self.parallel_config.pipeline_parallel
        for dp_rank in range(dp):
            for stage_id in range(pp):
                stages.append(self.get_pp_stage(dp_rank, stage_id))
        return stages

    def get_all_dp_groups(self) -> list[DPGroup]:
        """Get all DP groups in the topology."""
        groups = []
        tp = self.parallel_config.tensor_parallel
        pp = self.parallel_config.pipeline_parallel
        for tp_rank in range(tp):
            for pp_stage in range(pp):
                groups.append(self.get_dp_group(tp_rank, pp_stage))
        return groups

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "parallel_config": self.parallel_config.to_dict(),
            "positions": [p.to_dict() for p in self.positions],
            "num_workers": self.num_workers,
        }

    def __repr__(self) -> str:
        """String representation."""
        cfg = self.parallel_config
        return (
            f"WorkerTopology(DP={cfg.data_parallel}, TP={cfg.tensor_parallel}, "
            f"PP={cfg.pipeline_parallel}, workers={self.num_workers})"
        )
