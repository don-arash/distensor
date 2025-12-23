"""Sandbox coordinator server using distensor.hub.Hub.

This module provides a CoordinatorServer that wraps distensor.hub.Hub
for use in sandbox testing. It maintains backward compatibility with
the existing sandbox harness APIs.
"""

import logging
import signal

from distensor.hub import Hub, HubConfig, NodeInfo

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PORT = 50051


class CoordinatorServer:
    """Sandbox coordinator server using distensor.hub.Hub.

    Provides backward-compatible API for sandbox harnesses while
    delegating to the production Hub implementation.

    Example:
        server = CoordinatorServer(port=50051)
        server.start()
        server.wait_for_termination()

    With authentication enabled:
        server = CoordinatorServer(port=50051, auth_required=True)
    """

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        max_workers: int = 10,
        auth_required: bool = False,
    ) -> None:
        """Initialize the coordinator server.

        Args:
            port: Port to listen on.
            max_workers: Maximum gRPC thread pool workers.
            auth_required: Whether API key authentication is required.
                          Default is False for open-source sandbox use.
        """
        self.port = port
        self._hub = Hub(
            HubConfig(
                port=port,
                max_workers=max_workers,
                auth_required=auth_required,
                # Disable pruning for sandbox (workers may not send heartbeats)
                node_timeout_seconds=300.0,
            )
        )

    @property
    def node_registry(self):
        """Get the node registry (backward compat with worker_registry)."""
        return self._hub.node_registry

    @property
    def worker_registry(self):
        """Get the worker registry (alias for node_registry)."""
        return self._hub.node_registry

    @property
    def job_registry(self):
        """Get the job registry."""
        return self._hub.job_registry

    @property
    def topology_registry(self):
        """Get the topology registry."""
        return self._hub.topology_registry

    def start(self) -> None:
        """Start the coordinator server."""
        self._hub.start()
        logger.info(f"Coordinator started on port {self.port}")

    def wait_for_termination(self) -> None:
        """Wait for the server to terminate."""
        self._hub.wait_for_termination()

    def stop(self, grace: float = 5.0) -> None:
        """Stop the coordinator server.

        Args:
            grace: Grace period in seconds for ongoing requests.
        """
        logger.info("Stopping coordinator...")
        self._hub.stop(grace)

    def register_worker(
        self,
        worker_id: str,
        gpu_type: str = "A100",
        region: str = "us-east",
        endpoint: str = "",
    ) -> None:
        """Register a worker with the hub.

        Args:
            worker_id: Unique worker identifier.
            gpu_type: Type of GPU (e.g., "A100", "RTX4090").
            region: Geographic region.
            endpoint: gRPC endpoint address.
        """
        node = NodeInfo(
            node_id=worker_id,
            endpoint=endpoint or f"localhost:{50052 + hash(worker_id) % 100}",
            gpu_type=gpu_type,
            region=region,
        )
        self._hub.register_node(node)
        logger.info(f"Worker registered: {worker_id}")

    def unregister_worker(self, worker_id: str) -> bool:
        """Unregister a worker from the hub.

        Args:
            worker_id: Worker identifier.

        Returns:
            True if worker was unregistered, False if not found.
        """
        return self._hub.unregister_node(worker_id)


def main() -> None:
    """CLI entry point for sandbox coordinator."""
    import argparse

    parser = argparse.ArgumentParser(description="Sandbox Coordinator Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
    parser.add_argument(
        "--auth",
        action="store_true",
        help="Enable API key authentication",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable API key authentication (default)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="Maximum gRPC thread pool workers",
    )
    args = parser.parse_args()

    # Auth is disabled by default for open-source use
    auth_required = args.auth and not args.no_auth

    server = CoordinatorServer(
        port=args.port,
        max_workers=args.max_workers,
        auth_required=auth_required,
    )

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
