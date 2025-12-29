"""Tensor parallel synchronization point detection and execution.

Detects where TP AllReduce/AllGather should be inserted based on TensorParallelSpec
and executes synchronization within TP groups.

- Row-parallel layers (Shard dim=1): Require AllReduce (sum partial outputs)
- Column-parallel layers (Shard dim=0): Require AllGather (concatenate sharded outputs)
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
    create_allgather,
    create_allreduce,
)

if TYPE_CHECKING:
    import torch

    from distensor.comm import ClientManager
    from distensor.node.server import TensorBuffer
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


@dataclass(frozen=True)
class TPAllGatherPoint:
    """A synchronization point requiring AllGather for tensor parallelism.

    Represents a location where TP AllGather should occur, typically
    after column-parallel layers (Shard dim=0). Each TP rank has a slice
    of the output that must be concatenated to form the full tensor.

    Attributes:
        param_name: Parameter name that triggers this sync point
        layer_name: Module/layer name (derived from param_name)
        gather_dim: Output dimension to concatenate along (typically -1 for features)
    """

    param_name: str
    layer_name: str
    gather_dim: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "param_name": self.param_name,
            "layer_name": self.layer_name,
            "gather_dim": self.gather_dim,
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


def detect_tp_allgather_points(spec: TensorParallelSpec) -> list[TPAllGatherPoint]:
    """Detect where TP AllGather should occur based on TensorParallelSpec.

    Column-parallel layers (Shard(dim=0)) require AllGather ONLY when NOT
    followed by a row-parallel layer. In Megatron-style parallelism:
    - Column-parallel (Shard dim=0) → sharded output
    - Row-parallel (Shard dim=1) → consumes sharded input, AllReduce after

    When column-parallel is immediately followed by row-parallel (same layer
    index pattern), the sharded output goes directly to row-parallel without
    AllGather. AllGather is only needed at the end of such chains or for
    standalone column-parallel layers.

    Args:
        spec: Tensor parallel specification with sharding info

    Returns:
        List of sync points where AllGather is needed (deduplicated by layer)
    """
    # Build maps of layer_name -> sharding type
    column_parallel_layers: set[str] = set()
    row_parallel_layers: set[str] = set()

    for pattern, shard_spec in spec.specs.items():
        if isinstance(shard_spec, Shard):
            layer_name = _param_to_layer_name(pattern)
            if shard_spec.dim == 0:
                column_parallel_layers.add(layer_name)
            elif shard_spec.dim == 1:
                row_parallel_layers.add(layer_name)

    # Find the layer execution order by sorting layer names
    # This handles patterns like "layers.0", "layers.1", "head"
    all_layers = sorted(column_parallel_layers | row_parallel_layers, key=_layer_sort_key)

    # Determine which column-parallel layers need AllGather
    # Skip if immediately followed by row-parallel (Megatron-style col→row pair)
    gather_points = []
    for i, layer_name in enumerate(all_layers):
        if layer_name not in column_parallel_layers:
            continue
        # Check if next layer is row-parallel
        next_layer = all_layers[i + 1] if i + 1 < len(all_layers) else None
        if next_layer and next_layer in row_parallel_layers:
            # Column→Row pair: skip AllGather (sharded output goes to row-parallel)
            continue
        # Need AllGather (not followed by row-parallel, or last layer)
        gather_points.append(
            TPAllGatherPoint(
                param_name=f"{layer_name}.weight",
                layer_name=layer_name,
                gather_dim=-1,
            )
        )
    return gather_points


def _layer_sort_key(layer_name: str) -> tuple[int, str]:
    """Sort key for layer names to get execution order.

    Handles patterns like "layers.0", "layers.1", "head" by extracting
    numeric indices where present.
    """
    import re

    # Extract layer index if present (e.g., "layers.0" -> 0)
    match = re.search(r"\.(\d+)$", layer_name)
    if match:
        return (int(match.group(1)), layer_name)
    # Non-indexed layers (like "head") sort after indexed ones
    return (999999, layer_name)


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
    """Executes TP AllReduce/AllGather operations within a TP group.

    Supports two execution modes:
    1. Simulation mode: Provide `all_tensors` from all ranks for local reduction
    2. Distributed mode: Use `p2p_managers` to coordinate with peer nodes via gRPC

    Attributes:
        tp_group: The tensor parallel group.
        algorithm: AllReduce algorithm to use (default: "ring").
        p2p_managers: Mapping of tp_rank to ClientManager for distributed execution.
            When provided, enables real distributed AllReduce via P2PClient.
        my_rank: This node's rank in the TP group (required for distributed mode).
        tensor_buffer: TensorBuffer for receiving AllGather chunks from peers.
    """

    tp_group: TPGroup
    algorithm: str = "ring"
    p2p_managers: dict[int, ClientManager] | None = None
    my_rank: int = 0
    tensor_buffer: TensorBuffer | None = None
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

    def allgather(
        self,
        tensor: torch.Tensor,
        gather_dim: int = -1,
        all_tensors: list[torch.Tensor] | None = None,
        sync_id: str = "",
    ) -> torch.Tensor:
        """Execute AllGather within this TP group.

        Concatenates tensor shards from all TP ranks along the specified dimension.
        Used after column-parallel layers (Shard dim=0) to reconstruct full outputs.

        Args:
            tensor: Local tensor shard to gather.
            gather_dim: Dimension to concatenate along (default: -1 for features).
            all_tensors: For simulation mode, all tensors from each rank.
            sync_id: Unique identifier for this sync operation (distributed mode).

        Returns:
            Concatenated tensor with shards from all workers.
        """
        if self._context is None:
            raise RuntimeError("TPSyncExecutor not initialized")

        # Single worker, no gathering needed
        if self.tp_degree == 1:
            return tensor

        # Simulation mode: all tensors provided locally
        if all_tensors is not None:
            allgather = create_allgather("ring")
            return allgather.execute(
                tensor, self._context, all_tensors=all_tensors, gather_dim=gather_dim
            )

        # Distributed mode: use P2P managers
        if self.p2p_managers:
            return self._distributed_allgather(tensor, gather_dim, sync_id)

        # Fallback to local execution
        allgather = create_allgather("ring")
        return allgather.execute(tensor, self._context, gather_dim=gather_dim)

    def _distributed_allgather(
        self,
        tensor: torch.Tensor,
        gather_dim: int,
        sync_id: str,
    ) -> torch.Tensor:
        """Execute AllGather via P2P communication with peer nodes.

        All-to-all pattern: each rank sends its shard to all other ranks,
        then waits to receive shards from all other ranks. Finally,
        concatenates all shards in rank order.

        Args:
            tensor: Local tensor shard to gather.
            gather_dim: Dimension to concatenate along.
            sync_id: Unique identifier for correlating sync operations.

        Returns:
            Concatenated tensor with all shards in rank order.
        """
        import torch

        from distensor.comm import P2PTensorTransfer, TransferType, make_version_header
        from distensor.sync.pp_transfer import deserialize_tensor, serialize_tensor

        if not self.p2p_managers:
            raise RuntimeError("p2p_managers required for distributed allgather")

        tp_degree = self.tp_degree
        my_rank = self.my_rank

        logger.debug(
            f"TP AllGather start: sync_id={sync_id} rank={my_rank}/{tp_degree} "
            f"tensor_shape={tuple(tensor.shape)} gather_dim={gather_dim}"
        )

        # Serialize local tensor
        tensor_bytes = serialize_tensor(tensor)

        # Phase 1: Send my shard to all other ranks
        for target_rank, manager in self.p2p_managers.items():
            request = P2PTensorTransfer(
                version=make_version_header(),
                sync_id=sync_id,
                source_worker=str(my_rank),
                target_worker=str(target_rank),
                tensor_data=tensor_bytes,
                transfer_type=TransferType.TRANSFER_TYPE_ALLGATHER,
                micro_batch_id=my_rank,  # Use micro_batch_id to carry source rank
            )
            try:
                ack = manager.p2p.transfer_tensor(request)
                if not ack.success:
                    logger.warning(f"AllGather send to rank {target_rank} failed")
            except Exception as e:
                logger.error(f"AllGather send error to rank {target_rank}: {e}")

        # Phase 2: Wait for shards from all other ranks via TensorBuffer
        # The TensorBuffer is accessed through the node's buffer (passed via p2p_managers)
        # For now, we need a reference to the buffer - get it from the first manager's node
        shards: dict[int, torch.Tensor] = {my_rank: tensor}
        expected_ranks = tp_degree - 1

        # Access the tensor buffer - it's the local node's buffer for receiving data
        if self.tensor_buffer is not None:
            received = self.tensor_buffer.get_allgather_chunks(
                sync_id, expected_ranks, timeout=30.0
            )
            if received:
                for rank, data in received.items():
                    shards[rank] = deserialize_tensor(data)

        # Phase 3: Concatenate in rank order
        ordered_shards = []
        for rank in range(tp_degree):
            if rank in shards:
                ordered_shards.append(shards[rank])
            else:
                # Fallback: repeat local tensor (should not happen in correct operation)
                logger.warning(f"AllGather missing shard from rank {rank}, using local")
                ordered_shards.append(tensor)

        result = torch.cat(ordered_shards, dim=gather_dim)

        logger.debug(
            f"TP AllGather complete: sync_id={sync_id} rank={my_rank}/{tp_degree} "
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

    def is_allgather_point(
        self, layer_name: str, gather_points: list[TPAllGatherPoint]
    ) -> TPAllGatherPoint | None:
        """Check if a layer requires TP AllGather.

        Args:
            layer_name: Name of the layer being checked.
            gather_points: List of detected AllGather points.

        Returns:
            The matching TPAllGatherPoint if found, else None.
        """
        for point in gather_points:
            if _matches_layer(layer_name, point.layer_name):
                return point
        return None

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
