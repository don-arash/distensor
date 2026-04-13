"""Data parallel gradient synchronization.

Handles AllReduce of gradients across DP replicas at optimizer.step().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allreduce,
)

if TYPE_CHECKING:
    from distensor.comm import ClientManager
    from distensor.node.server import TensorBuffer
    from distensor.sync.groups import DPGroup


@dataclass
class DPSyncExecutor:
    """Executes gradient synchronization across DP replicas.

    Performs AllReduce of gradients at optimizer.step() time.
    Gradients are averaged (sum / dp_degree) for correct scaling.

    Attributes:
        dp_group: The data parallel group
        algorithm: AllReduce algorithm to use (from ParallelConfig.allreduce_op)
    """

    dp_group: DPGroup
    algorithm: str = "ring"
    p2p_managers: dict[int, ClientManager] | None = None
    my_rank: int = 0
    tensor_buffer: TensorBuffer | None = None
    _context: CollectiveContext | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Initialize collective context for this DP group."""
        participants = [
            Participant(worker_id=w.worker_id, rank=w.dp_rank) for w in self.dp_group.workers
        ]
        self._context = CollectiveContext(participants=participants)

    @property
    def dp_degree(self) -> int:
        """Data parallel degree."""
        return self.dp_group.size

    def _distributed_allreduce(
        self,
        tensor: torch.Tensor,
        param_name: str,
    ) -> torch.Tensor:
        """Execute AllReduce via P2P communication with peer DP replicas.

        Args:
            tensor: Local gradient tensor.
            param_name: Parameter name (used for sync_id).

        Returns:
            Reduced tensor.
        """
        from distensor.comm import P2PTensorTransfer, TransferType, make_version_header
        from distensor.sync.ring_allreduce import ring_allreduce

        if self.p2p_managers is None:
            raise RuntimeError("p2p_managers required for distributed DP allreduce")
        if self.tensor_buffer is None:
            raise RuntimeError("tensor_buffer required for distributed DP allreduce")

        sync_id = f"dp_grad_{param_name}"
        my_rank = self.my_rank
        dp_degree = self.dp_degree

        def send_chunk(
            target_rank: int, chunk_sync_id: str, payload: bytes, micro_batch_id: int
        ) -> None:
            manager = self.p2p_managers.get(target_rank)
            if manager is None:
                raise RuntimeError(f"Missing p2p manager for dp_rank={target_rank}")
            req = P2PTensorTransfer(
                version=make_version_header(),
                sync_id=chunk_sync_id,
                source_worker=str(my_rank),
                target_worker=str(target_rank),
                tensor_data=payload,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
                micro_batch_id=micro_batch_id,
            )
            ack = manager.p2p.transfer_tensor(req)
            if not ack.success:
                raise RuntimeError(f"DP allreduce send failed: sync_id={chunk_sync_id}")

        def recv_chunk(chunk_sync_id: str, timeout_seconds: float) -> bytes | None:
            return self.tensor_buffer.get_allreduce_chunk(
                chunk_sync_id, timeout=timeout_seconds
            )

        return ring_allreduce(
            tensor,
            group_size=dp_degree,
            my_rank=my_rank,
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            reduce_op=ReduceOp.SUM,
            sync_id=sync_id,
        )

    def sync_gradients(
        self,
        gradients: dict[str, torch.Tensor],
        all_gradients: dict[str, list[torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Synchronize gradients across all DP replicas.

        Performs AllReduce with averaging on each gradient tensor.

        Args:
            gradients: Dict mapping param names to local gradients
            all_gradients: For simulation mode, dict of param names to
                           list of gradients from each DP rank

        Returns:
            Dict of synchronized (averaged) gradients
        """
        if self._context is None:
            raise RuntimeError("DPSyncExecutor not initialized")

        # Single replica, no sync needed
        if self.dp_degree == 1:
            return gradients

        allreduce = create_allreduce(self.algorithm, ReduceOp.SUM)
        synced = {}

        for param_name, grad in gradients.items():
            if all_gradients is not None and param_name in all_gradients:
                # Simulation mode
                result = allreduce.execute(
                    grad,
                    self._context,
                    all_tensors=all_gradients[param_name],
                )
            else:
                if self.p2p_managers is not None:
                    result = self._distributed_allreduce(grad, param_name)
                else:
                    result = allreduce.execute(grad, self._context)

            # Average by DP degree
            synced[param_name] = result / self.dp_degree

        return synced

    def sync_tensor(
        self,
        tensor: torch.Tensor,
        all_tensors: list[torch.Tensor] | None = None,
        average: bool = True,
    ) -> torch.Tensor:
        """Synchronize a single tensor across DP replicas.

        Args:
            tensor: Local tensor to synchronize
            all_tensors: For simulation mode, all tensors from each rank
            average: Whether to average (divide by dp_degree)

        Returns:
            Synchronized tensor
        """
        if self._context is None:
            raise RuntimeError("DPSyncExecutor not initialized")

        # Single replica, no sync needed
        if self.dp_degree == 1:
            return tensor

        allreduce = create_allreduce(self.algorithm, ReduceOp.SUM)

        if all_tensors is not None:
            result = allreduce.execute(tensor, self._context, all_tensors=all_tensors)
        else:
            result = allreduce.execute(tensor, self._context)

        if average:
            result = result / self.dp_degree

        return result

    def compute_global_grad_norm(
        self,
        gradients: dict[str, torch.Tensor],
        all_gradients: dict[str, list[torch.Tensor]] | None = None,
    ) -> float:
        """Compute global gradient norm across all DP replicas.

        Used for gradient clipping with correct global norm.

        Args:
            gradients: Dict mapping param names to local gradients
            all_gradients: For simulation mode, dict of param names to
                           list of gradients from each DP rank

        Returns:
            Global L2 norm across all DP replicas
        """
        # Compute local squared norm
        local_sq_norm = torch.tensor(0.0)
        for grad in gradients.values():
            local_sq_norm = local_sq_norm + grad.norm().pow(2)

        # Sum squared norms across replicas
        if self.dp_degree > 1:
            if all_gradients is not None:
                # Simulation mode: compute all squared norms
                all_sq_norms = []
                for dp_rank in range(self.dp_degree):
                    sq_norm = torch.tensor(0.0)
                    for grads in all_gradients.values():
                        sq_norm = sq_norm + grads[dp_rank].norm().pow(2)
                    all_sq_norms.append(sq_norm)
                global_sq_norm = sum(all_sq_norms)
            else:
                # Real sync
                global_sq_norm = self.sync_tensor(local_sq_norm, average=False)
        else:
            global_sq_norm = local_sq_norm

        return float(global_sq_norm.sqrt())

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "dp_group": self.dp_group.to_dict(),
            "algorithm": self.algorithm,
            "dp_degree": self.dp_degree,
        }


def create_dp_sync_executor(
    dp_group: DPGroup,
    allreduce_op: str = "ring",
) -> DPSyncExecutor:
    """Create a DP sync executor for a data parallel group.

    Args:
        dp_group: The data parallel group
        allreduce_op: AllReduce algorithm from ParallelConfig

    Returns:
        Configured DPSyncExecutor
    """
    return DPSyncExecutor(dp_group=dp_group, algorithm=allreduce_op)
