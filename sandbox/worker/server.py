"""Worker gRPC server for sandbox mesh with P2P sync support."""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent import futures
from dataclasses import dataclass, field

import grpc

from distensor.proto import (
    Duration,
    P2PAck,
    P2PTensorTransfer,
    SyncEvent,
    SyncEventType,
    SyncPhase,
    TensorMetadata,
    Timestamp,
    TransferType,
    VersionHeader,
)
from distensor.proto.services_pb2_grpc import (
    P2PServiceServicer,
    WorkerServiceServicer,
    add_P2PServiceServicer_to_server,
    add_WorkerServiceServicer_to_server,
)
from distensor.proto.worker_pb2 import (
    BackwardMicrobatch,
    CommandResult,
    ForwardMicrobatch,
    HeartbeatRequest,
    HeartbeatResponse,
    LoadShardRequest,
    LoadShardResponse,
    PipelineCommand,
    SyncGradients,
    WorkerStatus,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50052
DEFAULT_P2P_PORT = 50053


def make_version_header() -> VersionHeader:
    """Create a version header."""
    return VersionHeader(protocol_version=65536)  # 1.0


def make_timestamp() -> Timestamp:
    """Create current timestamp."""
    now = time.time()
    return Timestamp(seconds=int(now), nanos=int((now % 1) * 1e9))


@dataclass
class WorkerPosition:
    """Worker position in the 4D grid."""

    dp_rank: int = 0
    tp_rank: int = 0
    pp_stage: int = 0


@dataclass
class SyncEventRecord:
    """Record of a sync event for observability."""

    event_type: SyncEventType
    tensor_size_bytes: int
    duration_ms: float
    participants: list[str]
    sync_id: str
    phase: SyncPhase
    micro_batch_id: int = 0
    timestamp: float = field(default_factory=time.time)


class TensorBuffer:
    """Thread-safe buffer for tensor data during sync operations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._activations: dict[str, bytes] = {}  # sync_id -> tensor data
        self._gradients: dict[str, bytes] = {}
        self._allreduce_chunks: dict[str, list[bytes]] = {}  # sync_id -> list of chunks
        self._conditions: dict[str, threading.Condition] = {}

    def _get_condition(self, key: str) -> threading.Condition:
        with self._lock:
            if key not in self._conditions:
                self._conditions[key] = threading.Condition()
            return self._conditions[key]

    def store_activation(self, sync_id: str, data: bytes) -> None:
        """Store activation data."""
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            self._activations[sync_id] = data
            cond.notify_all()

    def get_activation(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get activation data, waiting if necessary."""
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            if sync_id not in self._activations:
                cond.wait(timeout)
            return self._activations.pop(sync_id, None)

    def store_gradient(self, sync_id: str, data: bytes) -> None:
        """Store gradient data."""
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            self._gradients[sync_id] = data
            cond.notify_all()

    def get_gradient(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get gradient data, waiting if necessary."""
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            if sync_id not in self._gradients:
                cond.wait(timeout)
            return self._gradients.pop(sync_id, None)

    def add_allreduce_chunk(self, sync_id: str, data: bytes) -> None:
        """Add a chunk for allreduce."""
        with self._lock:
            if sync_id not in self._allreduce_chunks:
                self._allreduce_chunks[sync_id] = []
            self._allreduce_chunks[sync_id].append(data)

    def get_allreduce_chunks(self, sync_id: str) -> list[bytes]:
        """Get all chunks for allreduce."""
        with self._lock:
            return self._allreduce_chunks.pop(sync_id, [])


class SyncEventLogger:
    """Logger for sync events."""

    def __init__(self, worker_id: str, max_events: int = 1000) -> None:
        self._worker_id = worker_id
        self._lock = threading.Lock()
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
        """Log a sync event."""
        record = SyncEventRecord(
            event_type=event_type,
            tensor_size_bytes=tensor_size_bytes,
            duration_ms=duration_ms,
            participants=participants,
            sync_id=sync_id,
            phase=phase,
            micro_batch_id=micro_batch_id,
        )
        with self._lock:
            self._events.append(record)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events :]

        logger.info(
            f"[SYNC] {event_type.name} worker={self._worker_id} "
            f"size={tensor_size_bytes}B duration={duration_ms:.2f}ms "
            f"participants={participants}"
        )

    def get_events(self, limit: int = 100) -> list[SyncEvent]:
        """Get recent events as proto messages."""
        with self._lock:
            records = self._events[-limit:]

        events = []
        for r in records:
            events.append(
                SyncEvent(
                    version=make_version_header(),
                    timestamp=Timestamp(
                        seconds=int(r.timestamp), nanos=int((r.timestamp % 1) * 1e9)
                    ),
                    event_type=r.event_type,
                    worker_id=self._worker_id,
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
    """P2P service for direct worker-to-worker communication."""

    def __init__(
        self,
        worker_id: str,
        buffer: TensorBuffer,
        event_logger: SyncEventLogger,
    ) -> None:
        self.worker_id = worker_id
        self._buffer = buffer
        self._event_logger = event_logger

    def TransferTensor(
        self, request: P2PTensorTransfer, context: grpc.ServicerContext
    ) -> P2PAck:
        """Receive a tensor transfer from another worker."""
        del context  # unused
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
        else:
            return P2PAck(
                version=make_version_header(),
                sync_id=sync_id,
                success=False,
            )

        elapsed_ms = (time.time() - start) * 1000
        self._event_logger.log_event(
            event_type=event_type,
            tensor_size_bytes=len(tensor_data),
            duration_ms=elapsed_ms,
            participants=[source, self.worker_id],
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
        self, request_iterator: Iterator[P2PTensorTransfer], context: grpc.ServicerContext
    ) -> Iterator[P2PTensorTransfer]:
        """Bidirectional streaming for AllReduce operations."""
        del context  # unused

        for request in request_iterator:
            # Store incoming chunk
            self._buffer.add_allreduce_chunk(request.sync_id, request.tensor_data)

            # Echo back (in real impl, would do reduction)
            yield P2PTensorTransfer(
                version=make_version_header(),
                sync_id=request.sync_id,
                source_worker=self.worker_id,
                target_worker=request.source_worker,
                tensor_data=request.tensor_data,
                metadata=request.metadata,
                transfer_type=TransferType.TRANSFER_TYPE_ALLREDUCE,
            )


class WorkerServiceImpl(WorkerServiceServicer):
    """Worker service with sync support."""

    def __init__(
        self,
        worker_id: str,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        buffer: TensorBuffer | None = None,
        event_logger: SyncEventLogger | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.status = WorkerStatus.WORKER_STATUS_IDLE
        self.position = WorkerPosition()
        self._loaded_shards: dict[str, dict] = {}
        self._buffer = buffer or TensorBuffer()
        self._event_logger = event_logger or SyncEventLogger(worker_id)
        self._peer_channels: dict[str, grpc.Channel] = {}

    def set_position(self, dp_rank: int, tp_rank: int, pp_stage: int) -> None:
        """Set worker position in the 4D grid."""
        self.position = WorkerPosition(dp_rank=dp_rank, tp_rank=tp_rank, pp_stage=pp_stage)
        logger.info(f"Worker {self.worker_id} position: dp={dp_rank}, tp={tp_rank}, pp={pp_stage}")

    def _get_peer_stub(self, address: str) -> P2PServiceServicer:
        """Get or create a P2P stub for a peer."""
        from distensor.proto.services_pb2_grpc import P2PServiceStub

        if address not in self._peer_channels:
            self._peer_channels[address] = grpc.insecure_channel(address)
        return P2PServiceStub(self._peer_channels[address])

    def ExecuteCommand(
        self, request_iterator: Iterator[PipelineCommand], context: grpc.ServicerContext
    ) -> Iterator[CommandResult]:
        """Execute pipeline commands including sync operations."""
        del context  # unused

        for cmd in request_iterator:
            start = time.time()
            result = self._process_command(cmd)
            elapsed = time.time() - start

            yield CommandResult(
                success=result.get("success", True),
                output_data=result.get("output_data", b""),
                output_metadata=result.get("output_metadata"),
                execution_time=Duration(seconds=0, nanos=int(elapsed * 1e9)),
            )

    def _process_command(self, cmd: PipelineCommand) -> dict:
        """Process a single pipeline command."""
        if cmd.HasField("forward"):
            return self._process_forward(cmd.forward)
        elif cmd.HasField("backward"):
            return self._process_backward(cmd.backward)
        elif cmd.HasField("sync"):
            return self._process_sync(cmd.sync)
        elif cmd.HasField("load"):
            # Load activations from storage
            return {"success": True}
        elif cmd.HasField("save"):
            # Save activations to storage
            return {"success": True}
        else:
            return {"success": True}

    def _process_forward(self, fwd: ForwardMicrobatch) -> dict:
        """Process forward microbatch - receive activations from previous stage."""
        sync_id = f"fwd_{fwd.micro_batch_id}_{fwd.source_stage}_{fwd.target_stage}"

        if fwd.activations:
            # Store incoming activations
            self._buffer.store_activation(sync_id, fwd.activations)
            self._event_logger.log_event(
                event_type=SyncEventType.SYNC_EVENT_TYPE_PP_RECV,
                tensor_size_bytes=len(fwd.activations),
                duration_ms=0.0,
                participants=[f"stage_{fwd.source_stage}", self.worker_id],
                sync_id=sync_id,
                phase=SyncPhase.SYNC_PHASE_FORWARD,
                micro_batch_id=fwd.micro_batch_id,
            )

        # Simulate forward computation
        time.sleep(0.01)

        return {"success": True, "output_data": fwd.activations}

    def _process_backward(self, bwd: BackwardMicrobatch) -> dict:
        """Process backward microbatch - receive gradients from next stage."""
        sync_id = f"bwd_{bwd.micro_batch_id}_{bwd.source_stage}_{bwd.target_stage}"

        if bwd.gradients:
            # Store incoming gradients
            self._buffer.store_gradient(sync_id, bwd.gradients)
            self._event_logger.log_event(
                event_type=SyncEventType.SYNC_EVENT_TYPE_PP_RECV,
                tensor_size_bytes=len(bwd.gradients),
                duration_ms=0.0,
                participants=[f"stage_{bwd.source_stage}", self.worker_id],
                sync_id=sync_id,
                phase=SyncPhase.SYNC_PHASE_BACKWARD,
                micro_batch_id=bwd.micro_batch_id,
            )

        # Simulate backward computation
        time.sleep(0.01)

        return {"success": True, "output_data": bwd.gradients}

    def _process_sync(self, sync: SyncGradients) -> dict:
        """Process gradient sync (DP AllReduce)."""
        sync_id = sync.sync_id
        start = time.time()

        # In sandbox mode, just simulate the sync
        time.sleep(0.05)

        elapsed_ms = (time.time() - start) * 1000
        self._event_logger.log_event(
            event_type=SyncEventType.SYNC_EVENT_TYPE_DP_ALLREDUCE,
            tensor_size_bytes=0,  # Would be actual gradient size
            duration_ms=elapsed_ms,
            participants=[self.worker_id],  # Would include all DP workers
            sync_id=sync_id,
            phase=SyncPhase.SYNC_PHASE_BACKWARD,
        )

        return {"success": True}

    def LoadModelShard(
        self, request: LoadShardRequest, context: grpc.ServicerContext
    ) -> LoadShardResponse:
        """Load a model shard onto the worker."""
        del context  # unused
        start = time.time()
        time.sleep(0.1)  # Simulate loading

        shard_key = f"{request.job_id.uuid}:{request.stage_id}"
        self._loaded_shards[shard_key] = {
            "stage_id": request.stage_id,
            "layer_names": list(request.layer_names),
        }

        elapsed = time.time() - start
        memory_used = int(self.gpu_memory_gb * 0.1 * 1024 * 1024 * 1024)

        loaded_params = {}
        for layer_name in request.layer_names:
            loaded_params[layer_name] = TensorMetadata(
                shape=[1024, 1024],
                dtype=request.dtype or "float32",
                device="cuda:0",
                numel=1024 * 1024,
                size_bytes=1024 * 1024 * 4,
            )

        return LoadShardResponse(
            success=True,
            memory_used_bytes=memory_used,
            load_time=Duration(seconds=int(elapsed), nanos=int((elapsed % 1) * 1e9)),
            loaded_params=loaded_params,
        )

    def Heartbeat(
        self, request: HeartbeatRequest, context: grpc.ServicerContext
    ) -> HeartbeatResponse:
        """Handle heartbeat."""
        del request, context  # unused
        return HeartbeatResponse(ack=True, commands=[])

    def StreamHeartbeat(
        self, request_iterator: Iterator[HeartbeatRequest], context: grpc.ServicerContext
    ) -> Iterator[HeartbeatResponse]:
        """Stream heartbeats."""
        del context  # unused
        for _ in request_iterator:
            yield HeartbeatResponse(ack=True, commands=[])


class WorkerServer:
    """Worker server with P2P sync support."""

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        p2p_port: int = DEFAULT_P2P_PORT,
        worker_id: str | None = None,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        coordinator_endpoint: str | None = None,
    ) -> None:
        self.port = port
        self.p2p_port = p2p_port
        self.worker_id = worker_id or str(uuid.uuid4())
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.coordinator_endpoint = coordinator_endpoint

        # Shared buffer and logger
        self._buffer = TensorBuffer()
        self._event_logger = SyncEventLogger(self.worker_id)

        # Worker service
        self._service = WorkerServiceImpl(
            self.worker_id,
            gpu_type,
            gpu_memory_gb,
            buffer=self._buffer,
            event_logger=self._event_logger,
        )

        # P2P service
        self._p2p_service = P2PServiceImpl(
            self.worker_id,
            buffer=self._buffer,
            event_logger=self._event_logger,
        )

        # Main gRPC server (worker service)
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        add_WorkerServiceServicer_to_server(self._service, self._server)
        self._server.add_insecure_port(f"[::]:{port}")

        # P2P gRPC server
        self._p2p_server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_P2PServiceServicer_to_server(self._p2p_service, self._p2p_server)
        self._p2p_server.add_insecure_port(f"[::]:{p2p_port}")

        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def service(self) -> WorkerServiceImpl:
        """Get the worker service."""
        return self._service

    @property
    def event_logger(self) -> SyncEventLogger:
        """Get the event logger."""
        return self._event_logger

    def start(self) -> None:
        """Start both servers."""
        self._server.start()
        self._p2p_server.start()
        logger.info(
            f"Worker {self.worker_id} started on port {self.port}, P2P port {self.p2p_port}"
        )

        if self.coordinator_endpoint:
            self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to coordinator."""
        if not self.coordinator_endpoint:
            return

        while not self._stop_event.is_set():
            try:
                self._send_heartbeat()
            except Exception as e:
                logger.warning(f"Heartbeat failed: {e}")
            self._stop_event.wait(10.0)

    def _send_heartbeat(self) -> None:
        """Send heartbeat to coordinator."""
        logger.debug(f"Sending heartbeat to {self.coordinator_endpoint}")

    def wait_for_termination(self) -> None:
        """Wait for shutdown signal."""
        self._stop_event.wait()

    def stop(self, grace: float = 5.0) -> None:
        """Stop both servers."""
        logger.info(f"Stopping worker {self.worker_id}...")
        self._stop_event.set()
        self._server.stop(grace)
        self._p2p_server.stop(grace)


def main() -> None:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Sandbox Worker Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
    parser.add_argument(
        "--p2p-port", type=int, default=DEFAULT_P2P_PORT, help="P2P port for sync"
    )
    parser.add_argument("--worker-id", type=str, default=None, help="Worker ID")
    parser.add_argument(
        "--gpu-type", type=str, default=os.getenv("GPU_TYPE", "A100"), help="GPU type"
    )
    parser.add_argument(
        "--gpu-memory",
        type=float,
        default=float(os.getenv("GPU_MEMORY_GB", "40")),
        help="GPU memory GB",
    )
    parser.add_argument(
        "--coordinator",
        type=str,
        default=os.getenv("COORDINATOR_ENDPOINT"),
        help="Coordinator endpoint",
    )
    args = parser.parse_args()

    server = WorkerServer(
        port=args.port,
        p2p_port=args.p2p_port,
        worker_id=args.worker_id or os.getenv("WORKER_ID"),
        gpu_type=args.gpu_type,
        gpu_memory_gb=args.gpu_memory,
        coordinator_endpoint=args.coordinator,
    )

    def handle_signal(signum, frame):
        del signum, frame  # unused
        server.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    server.start()
    logger.info("Worker ready. Press Ctrl+C to stop.")
    server.wait_for_termination()
    logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
