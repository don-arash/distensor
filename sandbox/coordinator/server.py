"""Main gRPC server for sandbox coordinator."""

import logging
import signal
import threading
from concurrent import futures

import grpc

from distensor.proto.services_pb2_grpc import (
    add_CheckpointServiceServicer_to_server,
    add_JobServiceServicer_to_server,
    add_MeshServiceServicer_to_server,
    add_SyncServiceServicer_to_server,
    add_TrainingServiceServicer_to_server,
)
from sandbox.coordinator.checkpoint_service import CheckpointRegistry, CheckpointServiceImpl
from sandbox.coordinator.job_service import JobRegistry, JobServiceImpl
from sandbox.coordinator.mesh_service import MeshServiceImpl, WorkerRegistry
from sandbox.coordinator.sync_service import SyncServiceImpl, TopologyRegistry
from sandbox.coordinator.training_service import TrainingServiceImpl

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50051


class CoordinatorServer:
    def __init__(self, port: int = DEFAULT_PORT, max_workers: int = 10) -> None:
        self.port = port
        self.worker_registry = WorkerRegistry()
        self.job_registry = JobRegistry()
        self.checkpoint_registry = CheckpointRegistry()
        self.topology_registry = TopologyRegistry()

        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))

        add_MeshServiceServicer_to_server(MeshServiceImpl(self.worker_registry), self._server)
        add_JobServiceServicer_to_server(JobServiceImpl(self.job_registry), self._server)
        add_TrainingServiceServicer_to_server(TrainingServiceImpl(self.job_registry), self._server)
        add_CheckpointServiceServicer_to_server(
            CheckpointServiceImpl(self.checkpoint_registry), self._server
        )
        add_SyncServiceServicer_to_server(
            SyncServiceImpl(self.topology_registry), self._server
        )

        self._server.add_insecure_port(f"[::]:{port}")
        self._stop_event = threading.Event()

    def start(self) -> None:
        self._server.start()
        logger.info(f"Coordinator started on port {self.port}")

    def wait_for_termination(self) -> None:
        self._stop_event.wait()

    def stop(self, grace: float = 5.0) -> None:
        logger.info("Stopping coordinator...")
        self._server.stop(grace)
        self._stop_event.set()

    def register_worker(
        self, worker_id: str, gpu_type: str = "A100", region: str = "us-east"
    ) -> None:
        from sandbox.coordinator.mesh_service import WorkerInfo

        self.worker_registry.register(
            worker_id, WorkerInfo(worker_id=worker_id, gpu_type=gpu_type, region=region)
        )
        logger.info(f"Worker registered: {worker_id}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Sandbox Coordinator Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
    args = parser.parse_args()

    server = CoordinatorServer(port=args.port)

    def handle_signal(signum, frame):
        del signum, frame  # unused
        server.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    server.start()
    logger.info("Coordinator ready. Press Ctrl+C to stop.")
    server.wait_for_termination()
    logger.info("Coordinator stopped.")


if __name__ == "__main__":
    main()
