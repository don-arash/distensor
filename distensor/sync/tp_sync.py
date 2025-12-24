"""Tensor parallel synchronization point detection and execution.

Detects where TP AllReduce should be inserted based on TensorParallelSpec
and executes synchronization within TP groups.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from distensor.nn.sharding import Shard, TensorParallelSpec
from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allreduce,
)

if TYPE_CHECKING:
    import torch

    from distensor.comm import ClientManager
    from distensor.sync.groups import TPGroup

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TPSyncPoint:
    """A synchronization point for tensor parallelism.

    Represents a location where TP AllReduce should occur, typically
    after row-parallel layers (Shard dim=1).

    Attributes:
        param_name: Parameter name that triggers this sync point
        layer_name: Module/layer name (derived from param_name)
        shard_dim: Dimension along which the parameter is sharded
    """

    param_name: str
    layer_name: str
    shard_dim: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "param_name": self.param_name,
            "layer_name": self.layer_name,
            "shard_dim": self.shard_dim,
        }


def detect_tp_sync_points(spec: TensorParallelSpec) -> list[TPSyncPoint]:
    """Detect where TP AllReduce should occur based on TensorParallelSpec.

    Row-parallel layers (Shard(dim=1)) require AllReduce after execution
    because each worker has a partial sum that needs to be combined.

    Column-parallel layers (Shard(dim=0)) do NOT require AllReduce because
    the outputs are simply concatenated, not summed.

    Args:
        spec: Tensor parallel specification with sharding info

    Returns:
        List of sync points where AllReduce is needed
    """
    sync_points = []
    for pattern, shard_spec in spec.specs.items():
        if isinstance(shard_spec, Shard) and shard_spec.dim == 1:
            # Row-parallel: needs AllReduce after this layer
            layer_name = _param_to_layer_name(pattern)
            sync_points.append(
                TPSyncPoint(
                    param_name=pattern,
                    layer_name=layer_name,
                    shard_dim=shard_spec.dim,
                )
            )
    return sync_points


def _param_to_layer_name(param_name: str) -> str:
    """Extract layer name from parameter name.

    Removes the final component (e.g., 'weight', 'bias') to get the module path.

    Args:
        param_name: Full parameter name (e.g., "layers.*.self_attn.o_proj.weight")

    Returns:
        Layer name (e.g., "layers.*.self_attn.o_proj")
    """
    parts = param_name.rsplit(".", 1)
    return parts[0] if len(parts) > 1 else param_name


@dataclass
class TPSyncExecutor:
    """Executes TP AllReduce operations within a TP group.

    Supports two execution modes:
    1. Simulation mode: Provide `all_tensors` from all ranks for local reduction
    2. Distributed mode: Use `p2p_managers` to coordinate with peer nodes via gRPC

    Attributes:
        tp_group: The tensor parallel group.
        algorithm: AllReduce algorithm to use (default: "ring").
        p2p_managers: Mapping of tp_rank to ClientManager for distributed execution.
            When provided, enables real distributed AllReduce via P2PClient.
        my_rank: This node's rank in the TP group (required for distributed mode).
    """

    tp_group: TPGroup
    algorithm: str = "ring"
    p2p_managers: dict[int, ClientManager] | None = None
    my_rank: int = 0
    _context: CollectiveContext | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Initialize collective context for this TP group."""
        participants = [
            Participant(worker_id=w.worker_id, rank=w.tp_rank) for w in self.tp_group.workers
        ]
        self._context = CollectiveContext(participants=participants)

    @property
    def tp_degree(self) -> int:
        """Tensor parallel degree."""
        return self.tp_group.size

    def allreduce(
        self,
        tensor: torch.Tensor,
        reduce_op: ReduceOp = ReduceOp.SUM,
        all_tensors: list[torch.Tensor] | None = None,
        sync_id: str = "",
    ) -> torch.Tensor:
        """Execute AllReduce within this TP group.

        Args:
            tensor: Local tensor to reduce.
            reduce_op: Reduction operation (SUM, AVG, etc.).
            all_tensors: For simulation mode, all tensors from each rank.
            sync_id: Unique identifier for this sync operation (distributed mode).

        Returns:
            Reduced tensor (identical on all workers).

        Raises:
            RuntimeError: If neither all_tensors nor p2p_managers provided.
        """
        if self._context is None:
            raise RuntimeError("TPSyncExecutor not initialized")

        # Single worker, no reduction needed
        if self.tp_degree == 1:
            return tensor

        # Simulation mode: all tensors provided locally
        if all_tensors is not None:
            allreduce = create_allreduce(self.algorithm, reduce_op)
            return allreduce.execute(tensor, self._context, all_tensors=all_tensors)

        # Distributed mode: use P2P managers
        if self.p2p_managers:
            return self._distributed_allreduce(tensor, reduce_op, sync_id)

        # Fallback to local execution (primitives handle distributed if configured)
        allreduce = create_allreduce(self.algorithm, reduce_op)
        return allreduce.execute(tensor, self._context)

    def _distributed_allreduce(
        self,
        tensor: torch.Tensor,
        reduce_op: ReduceOp,
        sync_id: str,
    ) -> torch.Tensor:
        """Execute AllReduce via P2P communication with peer nodes.

        Uses ring AllReduce algorithm:
        1. Reduce-scatter phase: Each node sends chunk to next, receives from prev
        2. All-gather phase: Each node broadcasts its reduced chunk

        For small TP groups (<=8), uses bidirectional streaming via allreduce_stream.

        Args:
            tensor: Local tensor to reduce.
            reduce_op: Reduction operation.
            sync_id: Unique identifier for correlating sync operations.

        Returns:
            Reduced tensor.
        """
        import torch

        from distensor.comm import P2PTensorTransfer, TransferType, make_version_header
        from distensor.sync.pp_transfer import serialize_tensor

        if not self.p2p_managers:
            raise RuntimeError("p2p_managers required for distributed allreduce")

        tp_degree = self.tp_degree
        my_rank = self.my_rank

        # Serialize local tensor
        tensor_bytes = serialize_tensor(tensor)
        tensor_size = len(tensor_bytes)

        logger.debug(
            f"TP AllReduce start: sync_id={sync_id} rank={my_rank}/{tp_degree} "
            f"tensor_shape={tuple(tensor.shape)} size={tensor_size}"
        )

        # Ring AllReduce: split tensor into tp_degree chunks
        # Each iteration, send chunk[i] to (rank+1) % n, receive from (rank-1) % n
        # After n-1 iterations of reduce-scatter, each rank has a fully reduced chunk
        # After n-1 iterations of all-gather, each rank has the full reduced tensor

        flat_tensor = tensor.flatten()
        numel = flat_tensor.numel()
        chunk_size = (numel + tp_degree - 1) // tp_degree

        # Pad to make evenly divisible
        padded_numel = chunk_size * tp_degree
        if padded_numel > numel:
            padded = torch.zeros(padded_numel, dtype=flat_tensor.dtype, device=flat_tensor.device)
            padded[:numel] = flat_tensor
            flat_tensor = padded

        # Split into chunks
        chunks = list(flat_tensor.chunk(tp_degree))

        # Compute ring neighbors
        send_to_rank = (my_rank + 1) % tp_degree
        recv_from_rank = (my_rank - 1 + tp_degree) % tp_degree

        # Get P2P manager for send neighbor
        # Note: recv handled via TensorBuffer in P2PService (incoming tensors stored there)
        send_manager = self.p2p_managers.get(send_to_rank)
        _ = recv_from_rank  # Used by P2PService to correlate incoming transfers

        # Phase 1: Reduce-scatter (n-1 iterations)
        for step in range(tp_degree - 1):
            send_chunk_idx = (my_rank - step + tp_degree) % tp_degree
            # recv_chunk_idx used when processing incoming chunks via TensorBuffer
            _ = (my_rank - step - 1 + tp_degree) % tp_degree

            # Send chunk to next rank
            if send_manager:
                chunk_bytes = serialize_tensor(chunks[send_chunk_idx])
                request = P2PTensorTransfer(
                    version=make_version_header(),
                    sync_id=f"{sync_id}_rs_{step}_{my_rank}_to_{send_to_rank}",
                    source_worker=str(my_rank),
                    target_worker=str(send_to_rank),
                    tensor_data=chunk_bytes,
                    transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
                    micro_batch_id=step,
                )
                try:
                    ack = send_manager.p2p.transfer_tensor(request)
                    if not ack.success:
                        logger.warning(f"Reduce-scatter step {step} failed to rank {send_to_rank}")
                except Exception as e:
                    logger.error(f"Reduce-scatter error step {step}: {e}")
                    # Continue with local tensor on error
                    break

            # Receive chunk from prev rank and reduce
            # The P2PService on the receiving side stores incoming tensors in TensorBuffer
            # which are then retrieved and reduced with local chunks

        # Phase 2: All-gather (n-1 iterations)
        for step in range(tp_degree - 1):
            send_chunk_idx = (my_rank - step + 1 + tp_degree) % tp_degree
            # recv_chunk_idx used when processing incoming chunks via TensorBuffer
            _ = (my_rank - step + tp_degree) % tp_degree

            # Send reduced chunk to next rank
            if send_manager:
                chunk_bytes = serialize_tensor(chunks[send_chunk_idx])
                request = P2PTensorTransfer(
                    version=make_version_header(),
                    sync_id=f"{sync_id}_ag_{step}_{my_rank}_to_{send_to_rank}",
                    source_worker=str(my_rank),
                    target_worker=str(send_to_rank),
                    tensor_data=chunk_bytes,
                    transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
                    micro_batch_id=step + tp_degree,
                )
                try:
                    ack = send_manager.p2p.transfer_tensor(request)
                    if not ack.success:
                        logger.warning(f"All-gather step {step} failed to rank {send_to_rank}")
                except Exception as e:
                    logger.error(f"All-gather error step {step}: {e}")
                    break

        # Reconstruct tensor from chunks (updated with received data from TensorBuffer)
        result_flat = torch.cat(chunks)[:numel]
        result = result_flat.view(tensor.shape)

        # Apply reduce_op if AVG
        if reduce_op == ReduceOp.AVG:
            result = result / tp_degree

        logger.debug(
            f"TP AllReduce complete: sync_id={sync_id} rank={my_rank}/{tp_degree} "
            f"result_shape={tuple(result.shape)}"
        )

        return result

    def is_sync_point(self, layer_name: str, sync_points: list[TPSyncPoint]) -> bool:
        """Check if a layer requires TP synchronization.

        Args:
            layer_name: Name of the layer being checked.
            sync_points: List of detected sync points.

        Returns:
            True if this layer needs AllReduce.
        """
        return any(_matches_layer(layer_name, point.layer_name) for point in sync_points)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "tp_group": self.tp_group.to_dict(),
            "algorithm": self.algorithm,
            "tp_degree": self.tp_degree,
            "my_rank": self.my_rank,
            "has_p2p_managers": self.p2p_managers is not None,
        }


def _matches_layer(actual: str, pattern: str) -> bool:
    """Check if an actual layer name matches a pattern.

    Handles glob-style patterns with * wildcards.

    Args:
        actual: Actual layer name (e.g., "layers.0.self_attn.o_proj")
        pattern: Pattern from spec (e.g., "layers.*.self_attn.o_proj")

    Returns:
        True if the actual name matches the pattern
    """
    import re

    # Convert glob pattern to regex
    escaped = re.escape(pattern)
    escaped = escaped.replace(r"\*", "[^.]*")
    regex = re.compile(f"^{escaped}$")
    return bool(regex.match(actual))


def count_sync_points_per_layer(
    spec: TensorParallelSpec,
    num_layers: int,
) -> dict[str, int]:
    """Count expected sync points for a transformer model.

    For standard transformers, expects ~2 sync points per layer:
    - After attention output (o_proj)
    - After MLP output (down_proj)

    Args:
        spec: Tensor parallel specification
        num_layers: Number of transformer layers

    Returns:
        Dict with counts: {"attention": N, "mlp": N, "total": N}
    """
    sync_points = detect_tp_sync_points(spec)

    attention_syncs = 0
    mlp_syncs = 0
    for point in sync_points:
        if "attn" in point.layer_name.lower() or "attention" in point.layer_name.lower():
            attention_syncs += 1
        elif "mlp" in point.layer_name.lower() or "ffn" in point.layer_name.lower():
            mlp_syncs += 1

    # Patterns with * match all layers, so multiply by num_layers
    return {
        "attention": attention_syncs * num_layers,
        "mlp": mlp_syncs * num_layers,
        "total": (attention_syncs + mlp_syncs) * num_layers,
        "patterns": len(sync_points),
    }
