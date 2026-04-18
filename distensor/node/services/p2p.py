"""P2PService implementation for direct node-to-node communication."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from distensor.comm import make_version_header
from distensor.proto import (
    Duration,
    Error,
    ErrorCode,
    P2PAck,
    P2PTensorTransfer,
    ProbeRequest,
    ProbeResponse,
    SyncEvent,
    SyncEventType,
    SyncPhase,
    Timestamp,
    TransferType,
)
from distensor.proto.services_pb2_grpc import P2PServiceServicer

if TYPE_CHECKING:
    from collections.abc import Iterator

    import grpc

    from distensor.node.server import TensorBuffer

logger = logging.getLogger(__name__)


class SyncEventRecord:
    """Record of a sync event for observability."""

    def __init__(
        self,
        event_type: SyncEventType,
        tensor_size_bytes: int,
        duration_ms: float,
        participants: list[str],
        sync_id: str,
        phase: SyncPhase,
        micro_batch_id: int = 0,
    ) -> None:
        """Initialize sync event record.

        Args:
            event_type: Type of sync event.
            tensor_size_bytes: Size of transferred tensor.
            duration_ms: Duration of the operation.
            participants: Worker IDs involved.
            sync_id: Sync operation ID.
            phase: Training phase (forward/backward).
            micro_batch_id: Micro-batch identifier.
        """
        self.event_type = event_type
        self.tensor_size_bytes = tensor_size_bytes
        self.duration_ms = duration_ms
        self.participants = participants
        self.sync_id = sync_id
        self.phase = phase
        self.micro_batch_id = micro_batch_id
        self.timestamp = time.time()


class SyncEventLogger:
    """Logger for sync events."""

    def __init__(self, node_id: str, max_events: int = 1000) -> None:
        """Initialize sync event logger.

        Args:
            node_id: ID of this node.
            max_events: Maximum events to keep in history.
        """
        self._node_id = node_id
        self._events: list[SyncEventRecord] = []
        self._max_events = max_events

    def log_event(
        self,
        event_type: SyncEventType,
        tensor_size_bytes: int,
        duration_ms: float,
        participants: list[str],
        sync_id: str,
        phase: SyncPhase = SyncPhase.SYNC_PHASE_FORWARD,
        micro_batch_id: int = 0,
    ) -> None:
        """Log a sync event.

        Args:
            event_type: Type of sync event.
            tensor_size_bytes: Size of transferred tensor.
            duration_ms: Duration of the operation.
            participants: Worker IDs involved.
            sync_id: Sync operation ID.
            phase: Training phase.
            micro_batch_id: Micro-batch identifier.
        """
        record = SyncEventRecord(
            event_type=event_type,
            tensor_size_bytes=tensor_size_bytes,
            duration_ms=duration_ms,
            participants=participants,
            sync_id=sync_id,
            phase=phase,
            micro_batch_id=micro_batch_id,
        )
        self._events.append(record)
        if len(self._events) > self._max_events:
            self._events = self._events[-self._max_events :]

        # Log to standard logger
        try:
            event_name = SyncEventType.Name(event_type)
        except (ValueError, TypeError):
            event_name = str(event_type)

        logger.info(
            f"[SYNC] {event_name} node={self._node_id} "
            f"size={tensor_size_bytes}B duration={duration_ms:.2f}ms "
            f"participants={participants}"
        )

    def clear(self) -> int:
        """Clear all stored events.

        Returns:
            Number of events cleared.
        """
        count = len(self._events)
        self._events.clear()
        return count

    def get_events(self, limit: int = 100, since: float | None = None) -> list[SyncEvent]:
        """Get recent events as proto messages.

        Args:
            limit: Maximum events to return.
            since: Only return events after this timestamp (Unix seconds).

        Returns:
            List of SyncEvent proto messages.
        """
        if since is not None:
            records = (
                [e for e in self._events if e.timestamp > since][-limit:]
                if since is not None
                else self._events[-limit:]
            )
            events = []

            for r in records:
                events.append(
                    SyncEvent(
                        version=make_version_header(),
                        timestamp=Timestamp(
                            seconds=int(r.timestamp),
                            nanos=int((r.timestamp % 1) * 1e9),
                        ),
                        event_type=r.event_type,
                        worker_id=self._node_id,
                        tensor_size_bytes=r.tensor_size_bytes,
                        duration=Duration(
                            seconds=int(r.duration_ms / 1000),
                            nanos=int((r.duration_ms % 1000) * 1e6),
                        ),
                        participants=r.participants,
                        sync_id=r.sync_id,
                        phase=r.phase,
                        micro_batch_id=r.micro_batch_id,
                    )
                )
        return events


class P2PServiceImpl(P2PServiceServicer):
    """P2P service for direct node-to-node tensor transfers.

    Used for:
    - Pipeline parallel activation/gradient transfers
    - Tensor parallel AllReduce operations
    """

    def __init__(
        self,
        node_id: str,
        buffer: TensorBuffer,
        event_logger: SyncEventLogger | None = None,
    ) -> None:
        """Initialize P2P service.

        Args:
            node_id: ID of this node.
            buffer: Tensor buffer for storing received data.
            event_logger: Optional sync event logger.
        """
        self._node_id = node_id
        self._buffer = buffer
        self._event_logger = event_logger or SyncEventLogger(node_id)

    def TransferTensor(
        self,
        request: P2PTensorTransfer,
        context: grpc.ServicerContext,
    ) -> P2PAck:
        """Receive a tensor transfer from another node."""
        del context
        start = time.time()

        sync_id = request.sync_id
        transfer_type = request.transfer_type
        tensor_data = request.tensor_data
        source = request.source_worker

        if transfer_type == TransferType.TRANSFER_TYPE_ACTIVATION:
            self._buffer.store_activation(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_PP_RECV
            phase = SyncPhase.SYNC_PHASE_FORWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_GRADIENT:
            self._buffer.store_gradient(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_PP_RECV
            phase = SyncPhase.SYNC_PHASE_BACKWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_ALLREDUCE:
            self._buffer.add_allreduce_chunk(sync_id, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_TP_ALLREDUCE
            phase = SyncPhase.SYNC_PHASE_FORWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_ALLGATHER:
            # For AllGather, micro_batch_id carries the source rank
            source_rank = request.micro_batch_id
            self._buffer.store_allgather_chunk(sync_id, source_rank, tensor_data)
            event_type = SyncEventType.SYNC_EVENT_TYPE_TP_ALLGATHER
            phase = SyncPhase.SYNC_PHASE_FORWARD
        elif transfer_type == TransferType.TRANSFER_TYPE_REDUCE_SCATTER:
            self._buffer.add_allreduce_chunk(sync_id, tensor_data)  # Reuse buffer
            event_type = SyncEventType.SYNC_EVENT_TYPE_REDUCE_SCATTER
            phase = SyncPhase.SYNC_PHASE_BACKWARD
        else:
            return P2PAck(
                version=make_version_header(),
                sync_id=sync_id,
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message=f"Unsupported P2P transfer_type: {transfer_type}",
                ),
            )

        elapsed_ms = (time.time() - start) * 1000
        self._event_logger.log_event(
            event_type=event_type,
            tensor_size_bytes=len(tensor_data),
            duration_ms=elapsed_ms,
            participants=[source, self._node_id],
            sync_id=sync_id,
            phase=phase,
            micro_batch_id=request.micro_batch_id,
        )

        return P2PAck(
            version=make_version_header(),
            sync_id=sync_id,
            success=True,
        )

    def AllReduceStream(
        self,
        request_iterator: Iterator[P2PTensorTransfer],
        context: grpc.ServicerContext,
    ) -> Iterator[P2PTensorTransfer]:
        """Bidirectional streaming for AllReduce operations."""
        del context

        for request in request_iterator:
            # Store incoming chunk
            self._buffer.add_allreduce_chunk(request.sync_id, request.tensor_data)

            # Transport-only echo back. The ring reduction is driven at a higher
            # layer in distensor.sync.ring_allreduce, which sequences per-chunk
            # sends/recvs and performs reductions locally on the sender side.
            yield P2PTensorTransfer(
                version=make_version_header(),
                sync_id=request.sync_id,
                source_worker=self._node_id,
                target_worker=request.source_worker,
                tensor_data=request.tensor_data,
                metadata=request.metadata,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
            )

    def Probe(
        self,
        request: ProbeRequest,
        context: grpc.ServicerContext,
    ) -> ProbeResponse:
        """Handle probe request for network latency/bandwidth measurement.

        This is a lightweight RPC that echoes the payload size without storing
        anything in buffers. The caller measures RTT client-side.
        """
        del context
        payload_size = len(request.payload) if request.payload else 0
        return ProbeResponse(
            version=make_version_header(),
            probe_id=request.probe_id,
            success=True,
            payload_size_bytes=payload_size,
        )
