"""Sync Coordinator - central orchestrator for distributed communication.

Coordinates the three communication patterns for 4D parallel training:
- TP AllReduce: Within tensor parallel groups during forward/backward
- PP Transfer: P2P activation/gradient transfer between pipeline stages
- DP Sync: AllReduce across data parallel replicas at optimizer.step()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.sync.dp_sync import DPSyncExecutor
from distensor.sync.groups import WorkerTopology
from distensor.sync.pp_transfer import PPTransferExecutor
from distensor.sync.tp_sync import TPSyncExecutor, TPSyncPoint, detect_tp_sync_points

if TYPE_CHECKING:
    from distensor.comm.p2p import P2PManager
    from distensor.nn.sharding import TensorParallelSpec


@dataclass
class SyncCoordinator:
    """Central orchestrator for distributed communication patterns.

    Creates and manages communication groups and executors for TP, PP, and DP
    synchronization based on the parallelism configuration.

    Attributes:
        topology: Worker topology defining the 4D grid
        parallel_config: Parallelism configuration
        tensor_parallel_spec: Optional TP spec for sync point detection
    """

    topology: WorkerTopology
    parallel_config: ParallelConfig
    tensor_parallel_spec: TensorParallelSpec | None = None
    p2p_manager: P2PManager | None = None

    _tp_executors: dict[tuple[int, int], TPSyncExecutor] = field(
        default_factory=dict, init=False
    )
    _pp_executors: dict[tuple[int, int], PPTransferExecutor] = field(
        default_factory=dict, init=False
    )
    _dp_executors: dict[tuple[int, int], DPSyncExecutor] = field(
        default_factory=dict, init=False
    )
    _tp_sync_points: list[TPSyncPoint] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        """Initialize executors for all communication groups."""
        self._validate()
        self._init_tp_executors()
        self._init_pp_executors()
        self._init_dp_executors()
        self._init_tp_sync_points()

    def _validate(self) -> None:
        """Validate configuration consistency."""
        if self.topology.parallel_config != self.parallel_config:
            raise ConfigurationError(
                "Topology config doesn't match parallel config",
                {
                    "topology_config": self.topology.parallel_config.to_dict(),
                    "parallel_config": self.parallel_config.to_dict(),
                },
            )

        # Require tensor_parallel_spec when TP > 1
        if self.parallel_config.tensor_parallel > 1 and not self.tensor_parallel_spec:
            raise ConfigurationError(
                "tensor_parallel > 1 but no tensor_parallel_spec provided",
                {"tensor_parallel": self.parallel_config.tensor_parallel},
            )

    def _init_tp_executors(self) -> None:
        """Initialize TP executors for each (dp_rank, pp_stage) combination."""
        if self.parallel_config.tensor_parallel == 1:
            return

        for tp_group in self.topology.get_all_tp_groups():
            key = (tp_group.dp_rank, tp_group.pp_stage)
            self._tp_executors[key] = TPSyncExecutor(
                tp_group=tp_group,
                algorithm="ring",  # TP typically uses ring for small groups
            )

    def _init_pp_executors(self) -> None:
        """Initialize PP executors for each (dp_rank, stage_id) combination."""
        if self.parallel_config.pipeline_parallel == 1:
            return

        for pp_stage in self.topology.get_all_pp_stages():
            key = (pp_stage.dp_rank, pp_stage.stage_id)
            self._pp_executors[key] = PPTransferExecutor(
                stage=pp_stage,
                topology=self.topology,
                p2p_manager=self.p2p_manager,
            )

    def _init_dp_executors(self) -> None:
        """Initialize DP executors for each (tp_rank, pp_stage) combination."""
        if self.parallel_config.data_parallel == 1:
            return

        for dp_group in self.topology.get_all_dp_groups():
            key = (dp_group.tp_rank, dp_group.pp_stage)
            self._dp_executors[key] = DPSyncExecutor(
                dp_group=dp_group,
                algorithm=self.parallel_config.allreduce_op,
            )

    def _init_tp_sync_points(self) -> None:
        """Detect TP sync points from tensor parallel spec."""
        if self.tensor_parallel_spec is not None:
            self._tp_sync_points = detect_tp_sync_points(self.tensor_parallel_spec)

    # ==================== TP Synchronization ====================

    def get_tp_executor(
        self,
        dp_rank: int,
        pp_stage: int,
    ) -> TPSyncExecutor | None:
        """Get TP executor for a specific position.

        Args:
            dp_rank: Data parallel rank
            pp_stage: Pipeline stage

        Returns:
            TPSyncExecutor or None if TP=1
        """
        return self._tp_executors.get((dp_rank, pp_stage))

    def tp_allreduce(
        self,
        tensor: torch.Tensor,
        dp_rank: int,
        pp_stage: int,
        all_tensors: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute TP AllReduce for a tensor.

        Args:
            tensor: Local tensor to reduce
            dp_rank: Data parallel rank
            pp_stage: Pipeline stage
            all_tensors: For simulation mode, all tensors from each TP rank

        Returns:
            Reduced tensor
        """
        executor = self.get_tp_executor(dp_rank, pp_stage)
        if executor is None:
            return tensor  # TP=1, no reduction needed
        return executor.allreduce(tensor, all_tensors=all_tensors)

    def is_tp_sync_point(self, layer_name: str) -> bool:
        """Check if a layer requires TP synchronization.

        Args:
            layer_name: Name of the layer being checked

        Returns:
            True if this layer needs AllReduce
        """
        if not self._tp_sync_points:
            return False
        # Check any TP executor (sync points are the same for all)
        if self._tp_executors:
            executor = next(iter(self._tp_executors.values()))
            return executor.is_sync_point(layer_name, self._tp_sync_points)
        return False

    @property
    def tp_sync_points(self) -> list[TPSyncPoint]:
        """Get all TP sync points."""
        return list(self._tp_sync_points)

    # ==================== PP Transfer ====================

    def get_pp_executor(
        self,
        dp_rank: int,
        stage_id: int,
    ) -> PPTransferExecutor | None:
        """Get PP executor for a specific position.

        Args:
            dp_rank: Data parallel rank
            stage_id: Pipeline stage ID

        Returns:
            PPTransferExecutor or None if PP=1
        """
        return self._pp_executors.get((dp_rank, stage_id))

    def pp_send_activation(
        self,
        activation: torch.Tensor,
        micro_batch_id: int,
        dp_rank: int,
        stage_id: int,
        tp_rank: int = 0,
    ) -> None:
        """Send activation to next pipeline stage.

        Args:
            activation: Activation tensor to send
            micro_batch_id: Micro-batch identifier
            dp_rank: Data parallel rank
            stage_id: Current pipeline stage
            tp_rank: Tensor parallel rank
        """
        executor = self.get_pp_executor(dp_rank, stage_id)
        if executor is not None:
            executor.send_activation(activation, micro_batch_id, tp_rank)

    def pp_recv_activation(
        self,
        micro_batch_id: int,
        dp_rank: int,
        stage_id: int,
        tp_rank: int = 0,
    ) -> torch.Tensor | None:
        """Receive activation from previous pipeline stage.

        Args:
            micro_batch_id: Micro-batch identifier
            dp_rank: Data parallel rank
            stage_id: Current pipeline stage
            tp_rank: Tensor parallel rank

        Returns:
            Received activation or None
        """
        executor = self.get_pp_executor(dp_rank, stage_id)
        if executor is not None:
            return executor.recv_activation(micro_batch_id, tp_rank)
        return None

    def pp_send_gradient(
        self,
        gradient: torch.Tensor,
        micro_batch_id: int,
        dp_rank: int,
        stage_id: int,
        tp_rank: int = 0,
    ) -> None:
        """Send gradient to previous pipeline stage.

        Args:
            gradient: Gradient tensor to send
            micro_batch_id: Micro-batch identifier
            dp_rank: Data parallel rank
            stage_id: Current pipeline stage
            tp_rank: Tensor parallel rank
        """
        executor = self.get_pp_executor(dp_rank, stage_id)
        if executor is not None:
            executor.send_gradient(gradient, micro_batch_id, tp_rank)

    def pp_recv_gradient(
        self,
        micro_batch_id: int,
        dp_rank: int,
        stage_id: int,
        tp_rank: int = 0,
    ) -> torch.Tensor | None:
        """Receive gradient from next pipeline stage.

        Args:
            micro_batch_id: Micro-batch identifier
            dp_rank: Data parallel rank
            stage_id: Current pipeline stage
            tp_rank: Tensor parallel rank

        Returns:
            Received gradient or None
        """
        executor = self.get_pp_executor(dp_rank, stage_id)
        if executor is not None:
            return executor.recv_gradient(micro_batch_id, tp_rank)
        return None

    # ==================== DP Synchronization ====================

    def get_dp_executor(
        self,
        tp_rank: int,
        pp_stage: int,
    ) -> DPSyncExecutor | None:
        """Get DP executor for a specific position.

        Args:
            tp_rank: Tensor parallel rank
            pp_stage: Pipeline stage

        Returns:
            DPSyncExecutor or None if DP=1
        """
        return self._dp_executors.get((tp_rank, pp_stage))

    def dp_sync_gradients(
        self,
        gradients: dict[str, torch.Tensor],
        tp_rank: int,
        pp_stage: int,
        all_gradients: dict[str, list[torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Synchronize gradients across DP replicas.

        Called at optimizer.step() to average gradients.

        Args:
            gradients: Dict mapping param names to local gradients
            tp_rank: Tensor parallel rank
            pp_stage: Pipeline stage
            all_gradients: For simulation mode, all gradients from each DP rank

        Returns:
            Synchronized (averaged) gradients
        """
        executor = self.get_dp_executor(tp_rank, pp_stage)
        if executor is None:
            return gradients  # DP=1, no sync needed
        return executor.sync_gradients(gradients, all_gradients)

    def dp_compute_global_grad_norm(
        self,
        gradients: dict[str, torch.Tensor],
        tp_rank: int,
        pp_stage: int,
        all_gradients: dict[str, list[torch.Tensor]] | None = None,
    ) -> float:
        """Compute global gradient norm across DP replicas.

        Args:
            gradients: Dict mapping param names to local gradients
            tp_rank: Tensor parallel rank
            pp_stage: Pipeline stage
            all_gradients: For simulation mode, all gradients from each DP rank

        Returns:
            Global L2 norm
        """
        executor = self.get_dp_executor(tp_rank, pp_stage)
        if executor is None:
            # DP=1, compute local norm
            total_sq_norm = torch.tensor(0.0)
            for grad in gradients.values():
                total_sq_norm = total_sq_norm + grad.norm().pow(2)
            return float(total_sq_norm.sqrt())
        return executor.compute_global_grad_norm(gradients, all_gradients)

    # ==================== Utilities ====================

    @property
    def dp_degree(self) -> int:
        """Data parallel degree."""
        return self.parallel_config.data_parallel

    @property
    def tp_degree(self) -> int:
        """Tensor parallel degree."""
        return self.parallel_config.tensor_parallel

    @property
    def pp_degree(self) -> int:
        """Pipeline parallel degree."""
        return self.parallel_config.pipeline_parallel

    @property
    def total_workers(self) -> int:
        """Total number of workers."""
        return self.parallel_config.total_workers

    def clear_pp_buffers(self) -> None:
        """Clear all PP transfer buffers."""
        for executor in self._pp_executors.values():
            executor.clear_buffer()

    def summary(self) -> str:
        """Generate a summary of the sync configuration.

        Returns:
            Human-readable summary string
        """
        lines = [
            "Sync Coordinator Summary",
            "=" * 40,
            "",
            f"Data Parallel (DP):     {self.dp_degree}",
            f"Tensor Parallel (TP):   {self.tp_degree}",
            f"Pipeline Parallel (PP): {self.pp_degree}",
            f"Total Workers:          {self.total_workers}",
            "",
            "Communication Groups:",
            f"  TP Groups: {len(self._tp_executors)}",
            f"  PP Stages: {len(self._pp_executors)}",
            f"  DP Groups: {len(self._dp_executors)}",
            "",
            f"TP Sync Points: {len(self._tp_sync_points)}",
        ]

        if self._tp_sync_points:
            lines.append("  Patterns:")
            for point in self._tp_sync_points[:5]:
                lines.append(f"    - {point.layer_name}")
            if len(self._tp_sync_points) > 5:
                lines.append(f"    ... and {len(self._tp_sync_points) - 5} more")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "parallel_config": self.parallel_config.to_dict(),
            "topology": self.topology.to_dict(),
            "tp_executors": len(self._tp_executors),
            "pp_executors": len(self._pp_executors),
            "dp_executors": len(self._dp_executors),
            "tp_sync_points": [p.to_dict() for p in self._tp_sync_points],
        }

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"SyncCoordinator(DP={self.dp_degree}, TP={self.tp_degree}, "
            f"PP={self.pp_degree}, workers={self.total_workers})"
        )


def create_sync_coordinator(
    worker_ids: list[str],
    parallel_config: ParallelConfig,
    tensor_parallel_spec: TensorParallelSpec | None = None,
    p2p_manager: P2PManager | None = None,
) -> SyncCoordinator:
    """Create a sync coordinator from worker IDs and configuration.

    Factory function for convenient coordinator creation.

    Args:
        worker_ids: List of worker IDs
        parallel_config: Parallelism configuration
        tensor_parallel_spec: Optional TP spec for sync point detection
        p2p_manager: Optional P2P manager for PP transfers

    Returns:
        Configured SyncCoordinator
    """
    topology = WorkerTopology.from_worker_ids(worker_ids, parallel_config)
    return SyncCoordinator(
        topology=topology,
        parallel_config=parallel_config,
        tensor_parallel_spec=tensor_parallel_spec,
        p2p_manager=p2p_manager,
    )

