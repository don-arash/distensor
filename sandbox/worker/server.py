"""Worker gRPC server for sandbox mesh."""

import logging
import os
import signal
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent import futures

import grpc

from distensor.proto import Duration, TensorMetadata
from distensor.proto.services_pb2_grpc import (
    WorkerServiceServicer,
    add_WorkerServiceServicer_to_server,
)
from distensor.proto.worker_pb2 import (
    CommandResult,
    HeartbeatRequest,
    HeartbeatResponse,
    LoadShardRequest,
    LoadShardResponse,
    PipelineCommand,
    WorkerStatus,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50052


class WorkerServiceImpl(WorkerServiceServicer):
    def __init__(self, worker_id: str, gpu_type: str = "A100", gpu_memory_gb: float = 40.0) -> None:
        self.worker_id = worker_id
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.status = WorkerStatus.WORKER_STATUS_IDLE
        self._loaded_shards: dict[str, dict] = {}

    def ExecuteCommand(
        self, request_iterator: Iterator[PipelineCommand], context
    ) -> Iterator[CommandResult]:
        del context  # unused
        for _ in request_iterator:
            start = time.time()
            time.sleep(0.01)
            elapsed = time.time() - start
            yield CommandResult(
                success=True,
                execution_time=Duration(seconds=0, nanos=int(elapsed * 1e9)),
            )

    def LoadModelShard(self, request: LoadShardRequest, context) -> LoadShardResponse:
        del context  # unused
        start = time.time()
        time.sleep(0.1)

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

    def Heartbeat(self, request: HeartbeatRequest, context) -> HeartbeatResponse:
        del request, context  # unused
        return HeartbeatResponse(ack=True, commands=[])

    def StreamHeartbeat(
        self, request_iterator: Iterator[HeartbeatRequest], context
    ) -> Iterator[HeartbeatResponse]:
        del context  # unused
        for _ in request_iterator:
            yield HeartbeatResponse(ack=True, commands=[])


class WorkerServer:
    def __init__(
        self,
        port: int = DEFAULT_PORT,
        worker_id: str | None = None,
        gpu_type: str = "A100",
        gpu_memory_gb: float = 40.0,
        coordinator_endpoint: str | None = None,
    ) -> None:
        self.port = port
        self.worker_id = worker_id or str(uuid.uuid4())
        self.gpu_type = gpu_type
        self.gpu_memory_gb = gpu_memory_gb
        self.coordinator_endpoint = coordinator_endpoint

        self._service = WorkerServiceImpl(self.worker_id, gpu_type, gpu_memory_gb)
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        add_WorkerServiceServicer_to_server(self._service, self._server)
        self._server.add_insecure_port(f"[::]:{port}")

        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def start(self) -> None:
        self._server.start()
        logger.info(f"Worker {self.worker_id} started on port {self.port}")

        if self.coordinator_endpoint:
            self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        if not self.coordinator_endpoint:
            return

        while not self._stop_event.is_set():
            try:
                self._send_heartbeat()
            except Exception as e:
                logger.warning(f"Heartbeat failed: {e}")
            self._stop_event.wait(10.0)

    def _send_heartbeat(self) -> None:
        logger.debug(f"Sending heartbeat to {self.coordinator_endpoint}")

    def wait_for_termination(self) -> None:
        self._stop_event.wait()

    def stop(self, grace: float = 5.0) -> None:
        logger.info(f"Stopping worker {self.worker_id}...")
        self._stop_event.set()
        self._server.stop(grace)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Sandbox Worker Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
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
