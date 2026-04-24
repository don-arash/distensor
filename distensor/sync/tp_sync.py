"""Tensor parallel synchronization point detection and execution.

Detects where TP AllReduce/AllGather should be inserted based on TensorParallelSpec
and executes synchronization within TP groups.

- Row-parallel layers (Shard dim=1): Require AllReduce (sum partial outputs)
- Column-parallel layers (Shard dim=0): Require AllGather (concatenate sharded outputs)
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.nn.sharding import Shard, ShardingSpec
from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allgather,
    create_allreduce,
)

if TYPE_CHECKING:
    from distensor.comm import ClientManager
    from distensor.node.server import TensorBuffer
    from distensor.sync.groups import TPGroup

logger = logging.getLogger(__name__)


class _TPGradAllReduceFn(torch.autograd.Function):
    """Megatron-LM ``g`` identity operator: identity forward, AllReduce-SUM backward.

    Inserted at the **input** of a column-parallel layer when the input
    comes from an upstream AllGather. Its backward sums partial input
    gradients across the TP group, so the upstream AllGather's ordinary
    ``torch.cat``-split backward sees a consistent full tensor on every
    rank and each rank receives the correct slice.

    Without this marker, chained column-parallel layers silently drop
    cross-rank gradient contributions: each rank's backward takes the
    split of its *own* partial grad, producing ~10-20% element-wise
    error on the upstream shard weights (observed as ~1.7e-4 drift
    after one SGD step at lr=1e-2 in the sandbox grad_correctness_tp
    scenario).

    Placed at the layer input rather than inside AllGather because the
    *final* AllGather (right before the loss) has a grad_output that is
    already identical across ranks — a blanket AllReduce in AllGather's
    backward would double-count it. Placing this marker only at
    col-parallel inputs keeps the correctness local to where partials
    actually originate.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        executor: TPSyncExecutor,
        sync_id: str,
    ) -> torch.Tensor:
        ctx.executor = executor
        ctx.sync_id = sync_id
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        executor = ctx.executor
        # In-process lockstep tests share cat inputs across rank threads
        # (see ``distensor.training.tp_lockstep.run_lockstep``) so the
        # autograd engine already accumulates the per-rank partials via
        # the shared tensors. A real cross-rank AllReduce in backward
        # would deadlock here: main-thread autograd can't simultaneously
        # submit from every rank. Skip the sync when the executor isn't
        # the P2P distributed one — the math is already right.
        if not isinstance(executor, TPSyncExecutor):
            return grad_output, None, None
        # Both TPSyncExecutor.allreduce and the lockstep executor
        # default to SUM; omit the kwarg so this op works under both
        # wirings without interface drift.
        summed = executor.allreduce(
            grad_output.contiguous(),
            sync_id=f"{ctx.sync_id}:bwd",
        )
        return summed, None, None


class _TPAllReduceFn(torch.autograd.Function):
    """Megatron-LM ``g`` operator: AllReduce-SUM forward, identity backward.

    Wraps the row-parallel post-op AllReduce so the autograd engine can
    propagate through it. Without this Function,
    :meth:`TPSyncExecutor._distributed_allreduce` reconstructs its output
    from deserialized P2P bytes (``torch.cat`` of ``torch.load`` results) —
    no ``grad_fn``, and every upstream parameter receives zero gradient.
    The in-process lockstep simulator escapes the bug by building AllReduce
    from plain torch ops on shared rank tensors, so pre-existing in-process
    tests never caught it.

    Backward is identity because the row-parallel forward is
    ``y = sum_r y_r`` and the adjoint of the sum is the constant ``I`` for
    each summand. Downstream sees the same ``y`` on every rank, so
    ``grad_output = dL/dy`` is already identical across ranks — no
    cross-rank sync is needed to deliver the correct local
    ``grad_output`` into each rank's row-parallel ``Linear.backward``.

    Applied unconditionally by
    :func:`distensor.graph.tp_ops._make_allreduce_handler`. On the lockstep
    path the forward still delegates to ``executor.allreduce`` (unchanged
    behavior) and the backward's ``grad_output`` passthrough is sound
    because lockstep's shared-cat autograd already accumulates the
    upstream grads correctly; the only observable change is one extra
    identity node in the autograd graph.
    """

    @staticmethod
    def forward(
        ctx,  # noqa: ARG004
        x: torch.Tensor,
        executor: TPSyncExecutor,
        sync_id: str,
    ) -> torch.Tensor:
        return executor.allreduce(x.contiguous(), sync_id=sync_id)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # noqa: ARG004
        return grad_output, None, None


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


def detect_tp_sync_points(spec: ShardingSpec) -> list[TPSyncPoint]:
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


def detect_tp_allgather_points(spec: ShardingSpec) -> list[TPAllGatherPoint]:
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

        # Distributed mode: use P2P managers (explicitly configured)
        if self.p2p_managers is not None:
            return self._distributed_allreduce(tensor, reduce_op, sync_id)

        raise RuntimeError(
            "TPSyncExecutor.allreduce requires either simulation inputs (all_tensors) "
            "or distributed configuration (p2p_managers + tensor_buffer) when tp_degree > 1."
        )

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
        from distensor.comm import P2PTensorTransfer, TransferType, make_version_header
        from distensor.sync.ring_allreduce import ring_allreduce

        if self.p2p_managers is None:
            raise RuntimeError("p2p_managers required for distributed allreduce")
        if self.tensor_buffer is None:
            raise RuntimeError("tensor_buffer required for distributed allreduce")

        tp_degree = self.tp_degree
        my_rank = self.my_rank
        expected_peer_ranks = [r for r in range(tp_degree) if r != my_rank]

        logger.debug(
            f"TP AllReduce start: sync_id={sync_id} rank={my_rank}/{tp_degree} "
            f"tensor_shape={tuple(tensor.shape)}"
        )

        missing_peers = [r for r in expected_peer_ranks if r not in self.p2p_managers]
        if missing_peers:
            raise RuntimeError(
                f"Missing p2p managers for tp_ranks={missing_peers} in allreduce (sync_id={sync_id})"
            )

        def send_chunk(
            target_rank: int, chunk_sync_id: str, payload: bytes, micro_batch_id: int
        ) -> None:
            manager = self.p2p_managers.get(target_rank)
            if manager is None:
                raise RuntimeError(f"Missing p2p manager for tp_rank={target_rank}")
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
                raise RuntimeError(f"TP allreduce send failed: sync_id={chunk_sync_id}")

        def recv_chunk(chunk_sync_id: str, timeout_seconds: float) -> bytes | None:
            return self.tensor_buffer.get_allreduce_chunk(chunk_sync_id, timeout=timeout_seconds)

        op = ReduceOp.AVG if reduce_op == ReduceOp.AVG else ReduceOp.SUM
        result = ring_allreduce(
            tensor,
            group_size=tp_degree,
            my_rank=my_rank,
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            reduce_op=op,
            sync_id=sync_id,
        )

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
        timeout_seconds: float = 30.0,
    ) -> torch.Tensor:
        """Execute AllGather within this TP group.

        Concatenates tensor shards from all TP ranks along the specified dimension.
        Used after column-parallel layers (Shard dim=0) to reconstruct full outputs.

        Args:
            tensor: Local tensor shard to gather.
            gather_dim: Dimension to concatenate along (default: -1 for features).
            all_tensors: For simulation mode, all tensors from each rank.
            sync_id: Unique identifier for this sync operation (distributed mode).
            timeout_seconds: Timeout for waiting on peer shards in distributed mode.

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

        # Distributed mode: use P2P managers (explicitly configured)
        if self.p2p_managers is not None:
            return self._distributed_allgather(
                tensor, gather_dim=gather_dim, sync_id=sync_id, timeout_seconds=timeout_seconds
            )

        raise RuntimeError(
            "TPSyncExecutor.allgather requires either simulation inputs (all_tensors) "
            "or distributed configuration (p2p_managers + tensor_buffer) when tp_degree > 1."
        )

    def _distributed_allgather(
        self,
        tensor: torch.Tensor,
        gather_dim: int,
        sync_id: str,
        timeout_seconds: float,
    ) -> torch.Tensor:
        """Execute AllGather via P2P communication with peer nodes.

        All-to-all pattern: each rank sends its shard to all other ranks,
        then waits to receive shards from all other ranks. Finally,
        concatenates all shards in rank order.

        DEADLOCK RISK: All TP ranks must call this method concurrently.
        If any rank fails to participate (e.g., due to an earlier error or
        timeout), the remaining ranks will block on Phase 2 (waiting for
        shards) until timeout_seconds expires. Ensure all ranks enter
        AllGather together, or use the timeout to detect and recover from
        partial-group failures.

        Args:
            tensor: Local tensor shard to gather.
            gather_dim: Dimension to concatenate along.
            sync_id: Unique identifier for correlating sync operations.
            timeout_seconds: Timeout for waiting on peer shards.

        Returns:
            Concatenated tensor with all shards in rank order.
        """
        import torch

        from distensor.comm import P2PTensorTransfer, TransferType, make_version_header

        if self.p2p_managers is None:
            raise RuntimeError("p2p_managers required for distributed allgather")
        if self.tensor_buffer is None:
            raise RuntimeError("tensor_buffer required for distributed allgather")

        tp_degree = self.tp_degree
        my_rank = self.my_rank
        expected_peer_ranks = [r for r in range(tp_degree) if r != my_rank]

        logger.debug(
            f"TP AllGather start: sync_id={sync_id} rank={my_rank}/{tp_degree} "
            f"tensor_shape={tuple(tensor.shape)} gather_dim={gather_dim}"
        )

        # Serialize local tensor.
        buf = io.BytesIO()
        torch.save(tensor, buf)
        tensor_bytes = buf.getvalue()

        # Phase 1: Send my shard to all other ranks.
        for target_rank in expected_peer_ranks:
            manager = self.p2p_managers.get(target_rank)
            if manager is None:
                raise RuntimeError(
                    f"Missing p2p manager for tp_rank={target_rank} in allgather (sync_id={sync_id})"
                )
            request = P2PTensorTransfer(
                version=make_version_header(),
                sync_id=sync_id,
                source_worker=str(my_rank),
                target_worker=str(target_rank),
                tensor_data=tensor_bytes,
                transfer_type=TransferType.TRANSFER_TYPE_ALLGATHER,
                micro_batch_id=my_rank,  # Use micro_batch_id to carry source rank
            )
            ack = manager.p2p.transfer_tensor(request)
            if not ack.success:
                raise RuntimeError(
                    f"AllGather send failed: sync_id={sync_id} source_rank={my_rank} target_rank={target_rank}"
                )

        # Phase 2: Wait for shards from all other ranks via TensorBuffer.
        shards: dict[int, torch.Tensor] = {my_rank: tensor}
        received = self.tensor_buffer.get_allgather_chunks(
            sync_id, expected_ranks=tp_degree - 1, timeout=timeout_seconds
        )
        if received is None:
            raise TimeoutError(
                f"Timed out waiting for allgather shards: sync_id={sync_id} "
                f"rank={my_rank}/{tp_degree} expected_peers={expected_peer_ranks}"
            )
        missing = [r for r in expected_peer_ranks if r not in received]
        if missing:
            raise TimeoutError(
                f"Missing allgather shards: sync_id={sync_id} rank={my_rank}/{tp_degree} missing={missing}"
            )
        for rank, data in received.items():
            if rank == my_rank:
                continue
            if rank not in expected_peer_ranks:
                raise RuntimeError(
                    f"Unexpected allgather shard rank={rank} for sync_id={sync_id} rank={my_rank}/{tp_degree}"
                )
            buf = io.BytesIO(data)
            shards[rank] = torch.load(buf, map_location=tensor.device, weights_only=True)

        # Phase 3: Concatenate in rank order
        ordered_shards = []
        for rank in range(tp_degree):
            if rank not in shards:
                raise RuntimeError(
                    f"AllGather missing shard after receive: sync_id={sync_id} missing_rank={rank} "
                    f"rank={my_rank}/{tp_degree}"
                )
            ordered_shards.append(shards[rank])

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
    spec: ShardingSpec,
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
