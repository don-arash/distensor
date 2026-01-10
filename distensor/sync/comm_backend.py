"""Communication backend for sync operations.

Bridges the sync module with the transport layer for real distributed
communication. Provides tensor serialization and distributed collective
implementations using P2P connections.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.exceptions import CollectiveError, CommunicationError
from distensor.primitives import ReduceOp

if TYPE_CHECKING:
    from distensor.comm.p2p import P2PManager, PeerConnection
    from distensor.proto import common_pb2, worker_pb2
    from distensor.sync.groups import DPGroup, TPGroup


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes.

    Args:
        tensor: Tensor to serialize

    Returns:
        Serialized bytes
    """
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def tensor_from_bytes(data: bytes) -> torch.Tensor:
    """Deserialize bytes back to a tensor.

    Args:
        data: Serialized tensor bytes

    Returns:
        Deserialized tensor
    """
    buffer = io.BytesIO(data)
    return torch.load(buffer, weights_only=True)


def tensor_to_metadata(tensor: torch.Tensor) -> common_pb2.TensorMetadata:
    """Create TensorMetadata proto from a tensor.

    Args:
        tensor: Source tensor

    Returns:
        TensorMetadata proto message
    """
    from distensor.proto import common_pb2

    return common_pb2.TensorMetadata(
        shape=list(tensor.shape),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        numel=tensor.numel(),
        size_bytes=tensor.numel() * tensor.element_size(),
    )


def reduce_op_to_proto(op: ReduceOp) -> worker_pb2.ReductionOp:
    """Convert ReduceOp to proto enum.

    Args:
        op: Reduction operation

    Returns:
        Proto enum value
    """
    from distensor.proto import worker_pb2

    mapping = {
        ReduceOp.SUM: worker_pb2.REDUCTION_OP_SUM,
        ReduceOp.AVG: worker_pb2.REDUCTION_OP_MEAN,
        ReduceOp.MIN: worker_pb2.REDUCTION_OP_MIN,
        ReduceOp.MAX: worker_pb2.REDUCTION_OP_MAX,
    }
    return mapping.get(op, worker_pb2.REDUCTION_OP_SUM)


@dataclass
class DistributedAllReduce:
    """Distributed AllReduce using P2P connections.

    Implements ring AllReduce algorithm over P2P connections for
    tensor synchronization across workers in a group.

    Attributes:
        p2p_manager: P2P connection manager
        worker_addresses: Mapping of worker_id to address
        local_rank: This worker's rank in the group
        world_size: Total number of workers in the group
    """

    p2p_manager: P2PManager
    worker_addresses: dict[str, str]
    local_rank: int
    world_size: int
    _connections: dict[str, PeerConnection] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def _get_connection(self, worker_id: str) -> PeerConnection:
        """Get or create connection to a worker."""
        with self._lock:
            if worker_id in self._connections:
                return self._connections[worker_id]

            if worker_id not in self.worker_addresses:
                raise CommunicationError(
                    f"Unknown worker: {worker_id}",
                    {"worker_id": worker_id},
                )

            address = self.worker_addresses[worker_id]
            conn = self.p2p_manager.connect_to_peer(worker_id, address)
            self._connections[worker_id] = conn
            return conn

    def allreduce(
        self,
        tensor: torch.Tensor,
        worker_ids: list[str],
        reduce_op: ReduceOp = ReduceOp.SUM,
    ) -> torch.Tensor:
        """Execute AllReduce across workers.

        Uses ring AllReduce algorithm:
        1. Reduce-scatter phase: Each worker ends up with 1/n of result
        2. All-gather phase: Each worker gathers all chunks

        Args:
            tensor: Local tensor to reduce
            worker_ids: Worker IDs in rank order
            reduce_op: Reduction operation

        Returns:
            Reduced tensor (identical on all workers)
        """
        from distensor.proto import worker_pb2

        n = len(worker_ids)
        if n == 1:
            return tensor.clone()

        # Flatten for chunk operations
        flat = tensor.view(-1)
        chunk_size = (flat.numel() + n - 1) // n  # Ceiling division

        # Pad to make evenly divisible
        padded_size = chunk_size * n
        if flat.numel() < padded_size:
            padded = torch.zeros(padded_size, dtype=flat.dtype, device=flat.device)
            padded[: flat.numel()] = flat
            flat = padded

        # Split into chunks
        chunks = list(flat.chunk(n))

        # Ring reduce-scatter
        left_rank = (self.local_rank - 1) % n
        right_rank = (self.local_rank + 1) % n
        left_worker = worker_ids[left_rank]
        right_worker = worker_ids[right_rank]

        # Get connections
        right_conn = self._get_connection(right_worker)
        left_conn = self._get_connection(left_worker)

        # Reduce-scatter phase
        for step in range(n - 1):
            send_idx = (self.local_rank - step) % n
            recv_idx = (self.local_rank - step - 1) % n

            # Send chunk to right neighbor
            send_data = tensor_to_bytes(chunks[send_idx])
            msg = worker_pb2.ForwardMicrobatch(
                micro_batch_id=step,
                activations=send_data,
                source_stage=self.local_rank,
                target_stage=right_rank,
                metadata=tensor_to_metadata(chunks[send_idx]),
            )
            right_conn.send(msg)

            # Receive chunk from left neighbor
            recv_msg = left_conn.receive(worker_pb2.ForwardMicrobatch)
            recv_tensor = tensor_from_bytes(recv_msg.activations)

            # Reduce into our chunk
            if reduce_op in (ReduceOp.SUM, ReduceOp.AVG):
                chunks[recv_idx] = chunks[recv_idx] + recv_tensor
            elif reduce_op == ReduceOp.MIN:
                chunks[recv_idx] = torch.minimum(chunks[recv_idx], recv_tensor)
            elif reduce_op == ReduceOp.MAX:
                chunks[recv_idx] = torch.maximum(chunks[recv_idx], recv_tensor)

        # All-gather phase
        for step in range(n - 1):
            send_idx = (self.local_rank - step + 1) % n
            recv_idx = (self.local_rank - step) % n

            # Send reduced chunk to right
            send_data = tensor_to_bytes(chunks[send_idx])
            msg = worker_pb2.ForwardMicrobatch(
                micro_batch_id=n + step,
                activations=send_data,
                source_stage=self.local_rank,
                target_stage=right_rank,
                metadata=tensor_to_metadata(chunks[send_idx]),
            )
            right_conn.send(msg)

            # Receive from left
            recv_msg = left_conn.receive(worker_pb2.ForwardMicrobatch)
            recv_tensor = tensor_from_bytes(recv_msg.activations)
            chunks[recv_idx] = recv_tensor

        # Average if needed
        if reduce_op == ReduceOp.AVG:
            chunks = [c / n for c in chunks]

        # Concatenate and reshape
        result = torch.cat(chunks)[: tensor.numel()].view(tensor.shape)
        return result

    def close(self) -> None:
        """Close all connections."""
        with self._lock:
            for conn in self._connections.values():
                conn.close()
            self._connections.clear()


@dataclass
class DistributedPPTransfer:
    """Distributed PP activation/gradient transfer using P2P.

    Handles point-to-point tensor transfer between adjacent pipeline stages.

    Attributes:
        p2p_manager: P2P connection manager
        worker_addresses: Mapping of worker_id to address
    """

    p2p_manager: P2PManager
    worker_addresses: dict[str, str]
    _connections: dict[str, PeerConnection] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _pending_sends: dict[str, bytes] = field(default_factory=dict, init=False)

    def _get_connection(self, worker_id: str) -> PeerConnection:
        """Get or create connection to a worker."""
        with self._lock:
            if worker_id in self._connections:
                return self._connections[worker_id]

            if worker_id not in self.worker_addresses:
                raise CommunicationError(
                    f"Unknown worker: {worker_id}",
                    {"worker_id": worker_id},
                )

            address = self.worker_addresses[worker_id]
            conn = self.p2p_manager.connect_to_peer(worker_id, address)
            self._connections[worker_id] = conn
            return conn

    def send_activation(
        self,
        tensor: torch.Tensor,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
        target_worker: str,
    ) -> None:
        """Send activation to next pipeline stage.

        Args:
            tensor: Activation tensor to send
            micro_batch_id: Micro-batch identifier
            source_stage: Source pipeline stage
            target_stage: Target pipeline stage
            target_worker: Target worker ID
        """
        from distensor.proto import worker_pb2

        conn = self._get_connection(target_worker)
        data = tensor_to_bytes(tensor)
        msg = worker_pb2.ForwardMicrobatch(
            micro_batch_id=micro_batch_id,
            activations=data,
            source_stage=source_stage,
            target_stage=target_stage,
            metadata=tensor_to_metadata(tensor),
        )
        conn.send(msg)

    def recv_activation(
        self,
        source_worker: str,
    ) -> tuple[torch.Tensor, int]:
        """Receive activation from previous pipeline stage.

        Args:
            source_worker: Source worker ID

        Returns:
            Tuple of (tensor, micro_batch_id)
        """
        from distensor.proto import worker_pb2

        conn = self._get_connection(source_worker)
        msg = conn.receive(worker_pb2.ForwardMicrobatch)
        tensor = tensor_from_bytes(msg.activations)
        return tensor, msg.micro_batch_id

    def send_gradient(
        self,
        tensor: torch.Tensor,
        micro_batch_id: int,
        source_stage: int,
        target_stage: int,
        target_worker: str,
    ) -> None:
        """Send gradient to previous pipeline stage.

        Args:
            tensor: Gradient tensor to send
            micro_batch_id: Micro-batch identifier
            source_stage: Source pipeline stage
            target_stage: Target pipeline stage
            target_worker: Target worker ID
        """
        from distensor.proto import worker_pb2

        conn = self._get_connection(target_worker)
        data = tensor_to_bytes(tensor)
        msg = worker_pb2.BackwardMicrobatch(
            micro_batch_id=micro_batch_id,
            gradients=data,
            source_stage=source_stage,
            target_stage=target_stage,
            metadata=tensor_to_metadata(tensor),
        )
        conn.send(msg)

    def recv_gradient(
        self,
        source_worker: str,
    ) -> tuple[torch.Tensor, int]:
        """Receive gradient from next pipeline stage.

        Args:
            source_worker: Source worker ID

        Returns:
            Tuple of (tensor, micro_batch_id)
        """
        from distensor.proto import worker_pb2

        conn = self._get_connection(source_worker)
        msg = conn.receive(worker_pb2.BackwardMicrobatch)
        tensor = tensor_from_bytes(msg.gradients)
        return tensor, msg.micro_batch_id

    def close(self) -> None:
        """Close all connections."""
        with self._lock:
            for conn in self._connections.values():
                conn.close()
            self._connections.clear()


@dataclass
class CommBackend:
    """Unified communication backend for sync operations.

    Provides the communication layer for all sync operations:
    - TP AllReduce via P2P
    - PP activation/gradient transfer via P2P
    - DP gradient sync via P2P

    Attributes:
        p2p_manager: P2P connection manager
        worker_addresses: Mapping of worker_id to address
        local_worker_id: This worker's ID
    """

    p2p_manager: P2PManager
    worker_addresses: dict[str, str]
    local_worker_id: str
    _allreduce_backends: dict[str, DistributedAllReduce] = field(default_factory=dict, init=False)
    _pp_transfer: DistributedPPTransfer | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def get_allreduce_backend(
        self,
        group_key: str,
        worker_ids: list[str],
        local_rank: int,
    ) -> DistributedAllReduce:
        """Get or create AllReduce backend for a communication group.

        Args:
            group_key: Unique key for this group (e.g., "tp_0_0" or "dp_0_0")
            worker_ids: Worker IDs in rank order
            local_rank: This worker's rank in the group

        Returns:
            DistributedAllReduce backend
        """
        with self._lock:
            if group_key not in self._allreduce_backends:
                # Filter addresses to only include group members
                group_addresses = {
                    wid: self.worker_addresses[wid]
                    for wid in worker_ids
                    if wid in self.worker_addresses
                }
                self._allreduce_backends[group_key] = DistributedAllReduce(
                    p2p_manager=self.p2p_manager,
                    worker_addresses=group_addresses,
                    local_rank=local_rank,
                    world_size=len(worker_ids),
                )
            return self._allreduce_backends[group_key]

    def get_pp_transfer(self) -> DistributedPPTransfer:
        """Get PP transfer backend.

        Returns:
            DistributedPPTransfer backend
        """
        with self._lock:
            if self._pp_transfer is None:
                self._pp_transfer = DistributedPPTransfer(
                    p2p_manager=self.p2p_manager,
                    worker_addresses=self.worker_addresses,
                )
            return self._pp_transfer

    def tp_allreduce(
        self,
        tensor: torch.Tensor,
        tp_group: TPGroup,
        reduce_op: ReduceOp = ReduceOp.SUM,
    ) -> torch.Tensor:
        """Execute TP AllReduce.

        Args:
            tensor: Local tensor to reduce
            tp_group: Tensor parallel group
            reduce_op: Reduction operation

        Returns:
            Reduced tensor
        """
        if tp_group.size == 1:
            return tensor.clone()

        worker_ids = tp_group.worker_ids
        local_rank = self._find_local_rank(worker_ids)
        if local_rank is None:
            raise CollectiveError(
                "Local worker not in TP group",
                {"local_worker": self.local_worker_id, "group": worker_ids},
            )

        group_key = f"tp_{tp_group.dp_rank}_{tp_group.pp_stage}"
        backend = self.get_allreduce_backend(group_key, worker_ids, local_rank)
        return backend.allreduce(tensor, worker_ids, reduce_op)

    def dp_allreduce(
        self,
        tensor: torch.Tensor,
        dp_group: DPGroup,
        reduce_op: ReduceOp = ReduceOp.SUM,
    ) -> torch.Tensor:
        """Execute DP AllReduce.

        Args:
            tensor: Local tensor to reduce
            dp_group: Data parallel group
            reduce_op: Reduction operation

        Returns:
            Reduced tensor
        """
        if dp_group.size == 1:
            return tensor.clone()

        worker_ids = dp_group.worker_ids
        local_rank = self._find_local_rank(worker_ids)
        if local_rank is None:
            raise CollectiveError(
                "Local worker not in DP group",
                {"local_worker": self.local_worker_id, "group": worker_ids},
            )

        group_key = f"dp_{dp_group.tp_rank}_{dp_group.pp_stage}"
        backend = self.get_allreduce_backend(group_key, worker_ids, local_rank)
        return backend.allreduce(tensor, worker_ids, reduce_op)

    def dp_allgather(
        self,
        shard: torch.Tensor,
        dp_group: DPGroup,
    ) -> torch.Tensor:
        """Execute DP AllGather.

        Each rank starts with a shard and ends with the full concatenated tensor.
        Used by ZeRO-3 to materialize full parameters.

        Args:
            shard: Local tensor shard.
            dp_group: Data parallel group.

        Returns:
            Full concatenated tensor (all shards from all ranks).
        """
        if dp_group.size == 1:
            return shard.flatten()

        worker_ids = dp_group.worker_ids
        local_rank = self._find_local_rank(worker_ids)
        if local_rank is None:
            raise CollectiveError(
                "Local worker not in DP group",
                {"local_worker": self.local_worker_id, "group": worker_ids},
            )

        # Note: This uses the same ring algorithm but only the all-gather phase.
        # For now, we use the full allreduce infrastructure.
        # A dedicated AllGather backend could be added for better efficiency.
        group_key = f"dp_ag_{dp_group.tp_rank}_{dp_group.pp_stage}"
        backend = self.get_allreduce_backend(group_key, worker_ids, local_rank)
        # AllGather is not directly supported by DistributedAllReduce; for now
        # we fall back to a simple gather pattern using allreduce infrastructure.
        # This is a placeholder - real ZeRO-3 will use ring_allgather directly.
        raise NotImplementedError(
            "dp_allgather is not yet implemented in CommBackend. "
            "Use ring_allgather directly with P2P callbacks for ZeRO-3."
        )

    def dp_reducescatter(
        self,
        tensor: torch.Tensor,
        dp_group: DPGroup,
        reduce_op: ReduceOp = ReduceOp.SUM,
    ) -> torch.Tensor:
        """Execute DP ReduceScatter.

        Each rank ends with 1/n of the fully reduced tensor.
        Used by ZeRO-2/3 for gradient sharding.

        Args:
            tensor: Full tensor to reduce and scatter.
            dp_group: Data parallel group.
            reduce_op: Reduction operation.

        Returns:
            Local shard of the reduced tensor (1/n of the full result).
        """
        if dp_group.size == 1:
            return tensor.clone()

        worker_ids = dp_group.worker_ids
        local_rank = self._find_local_rank(worker_ids)
        if local_rank is None:
            raise CollectiveError(
                "Local worker not in DP group",
                {"local_worker": self.local_worker_id, "group": worker_ids},
            )

        # Note: This uses the same ring algorithm but only the reduce-scatter phase.
        # For now, this is a placeholder - real ZeRO-2/3 will use ring_reducescatter directly.
        raise NotImplementedError(
            "dp_reducescatter is not yet implemented in CommBackend. "
            "Use ring_reducescatter directly with P2P callbacks for ZeRO-2/3."
        )

    def _find_local_rank(self, worker_ids: list[str]) -> int | None:
        """Find local worker's rank in a list of worker IDs."""
        for i, wid in enumerate(worker_ids):
            if wid == self.local_worker_id:
                return i
        return None

    def close(self) -> None:
        """Close all communication backends."""
        with self._lock:
            for backend in self._allreduce_backends.values():
                backend.close()
            self._allreduce_backends.clear()
            if self._pp_transfer is not None:
                self._pp_transfer.close()
                self._pp_transfer = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "local_worker_id": self.local_worker_id,
            "num_worker_addresses": len(self.worker_addresses),
            "num_allreduce_backends": len(self._allreduce_backends),
            "has_pp_transfer": self._pp_transfer is not None,
        }
