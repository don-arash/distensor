"""Hub gRPC server implementation."""

from __future__ import annotations

import logging
import signal
import threading
from concurrent import futures
from typing import TYPE_CHECKING

import grpc

if TYPE_CHECKING:
    from distensor.comm.grpc_client import ClientManager
    from distensor.nn import DistributedModel
    from distensor.optim import DistributedOptimizer
    from distensor.training import Trainer

from distensor.auth.interceptor import HubAuthInterceptor
from distensor.hub.config import HubConfig, NodeInfo
from distensor.hub.connections import NodeConnectionPool
from distensor.hub.registry.jobs import JobRegistry
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.registry.topology import TopologyRegistry
from distensor.hub.services.checkpoint import CheckpointServiceImpl
from distensor.hub.services.job import JobServiceImpl
from distensor.hub.services.mesh import MeshServiceImpl
from distensor.hub.services.sync import SyncServiceImpl
from distensor.hub.services.training import TrainingServiceImpl
from distensor.proto.services_pb2_grpc import (
    add_CheckpointServiceServicer_to_server,
    add_JobServiceServicer_to_server,
    add_MeshServiceServicer_to_server,
    add_SyncServiceServicer_to_server,
    add_TrainingServiceServicer_to_server,
)

logger = logging.getLogger(__name__)


class Hub:
    """disTensor orchestration hub.

    The hub is the central control plane for distributed training:
    - Manages node registration and health
    - Handles job submission and lifecycle
    - Assigns topology for 4D parallelism
    - Coordinates checkpointing

    Example:
        hub = Hub(HubConfig(port=50051))
        hub.start()
        hub.wait_for_termination()
    """

    def __init__(self, config: HubConfig | None = None) -> None:
        """Initialize the hub.

        Args:
            config: Hub configuration. Uses defaults if not provided.
        """
        self._config = config or HubConfig()

        # Registries
        self._node_registry = NodeRegistry(stale_timeout=self._config.node_timeout_seconds)
        self._job_registry = JobRegistry()
        self._topology_registry = TopologyRegistry()

        # Node connection pool for communicating with workers
        self._connection_pool = NodeConnectionPool(
            tls_config=self._config.tls_config,
            timeout_seconds=self._config.node_timeout_seconds,
        )

        # gRPC server
        self._server = self._create_server()
        self._stop_event = threading.Event()
        self._prune_thread: threading.Thread | None = None

    def _create_server(self) -> grpc.Server:
        """Create and configure the gRPC server."""
        # Create interceptors
        interceptors: list[grpc.ServerInterceptor] = []
        if self._config.auth_required:
            interceptors.append(
                HubAuthInterceptor(
                    validator=self._config.auth_validator,
                )
            )

        # Create server
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self._config.max_workers),
            interceptors=interceptors,
        )

        # Add services
        add_MeshServiceServicer_to_server(
            MeshServiceImpl(self._node_registry, self._connection_pool, self._config),
            server,
        )
        add_JobServiceServicer_to_server(
            JobServiceImpl(self._job_registry),
            server,
        )
        add_TrainingServiceServicer_to_server(
            TrainingServiceImpl(self._job_registry, self._node_registry),
            server,
        )
        add_CheckpointServiceServicer_to_server(
            CheckpointServiceImpl(),
            server,
        )
        add_SyncServiceServicer_to_server(
            SyncServiceImpl(self._topology_registry, self._connection_pool),
            server,
        )

        # Bind to address
        address = f"{self._config.host}:{self._config.port}"
        if self._config.tls_config is not None:
            # TLS enabled - read certificates using TLSConfig paths
            tls = self._config.tls_config
            key = tls.private_key_path.read_bytes() if tls.private_key_path else None
            cert = tls.certificate_chain_path.read_bytes() if tls.certificate_chain_path else None
            root_certs = tls.root_certs_path.read_bytes() if tls.root_certs_path else None
            creds = grpc.ssl_server_credentials(
                [(key, cert)] if key and cert else [],
                root_certificates=root_certs,
                require_client_auth=root_certs is not None,
            )
            server.add_secure_port(address, creds)
            logger.info(f"Hub configured with TLS on {address}")
        else:
            server.add_insecure_port(address)
            logger.info(f"Hub configured (insecure) on {address}")

        return server

    @property
    def node_registry(self) -> NodeRegistry:
        """Get the node registry."""
        return self._node_registry

    @property
    def job_registry(self) -> JobRegistry:
        """Get the job registry."""
        return self._job_registry

    @property
    def topology_registry(self) -> TopologyRegistry:
        """Get the topology registry."""
        return self._topology_registry

    @property
    def connection_pool(self) -> NodeConnectionPool:
        """Get the node connection pool."""
        return self._connection_pool

    @property
    def config(self) -> HubConfig:
        """Get the hub configuration."""
        return self._config

    def register_node(self, node: NodeInfo) -> None:
        """Register a node with both the registry and connection pool.

        Args:
            node: Node information.
        """
        self._node_registry.register(node.node_id, node)
        self._connection_pool.register(node)
        logger.info(f"Node registered: {node.node_id} at {node.endpoint}")

    def unregister_node(self, node_id: str) -> bool:
        """Unregister a node from both the registry and connection pool.

        Args:
            node_id: Node identifier.

        Returns:
            True if node was unregistered, False if not found.
        """
        registry_removed = self._node_registry.unregister(node_id)
        pool_removed = self._connection_pool.unregister(node_id)
        if registry_removed or pool_removed:
            logger.info(f"Node unregistered: {node_id}")
        return registry_removed or pool_removed

    def get_node_client(self, node_id: str) -> ClientManager | None:
        """Get a gRPC client for communicating with a node.

        Args:
            node_id: Node identifier.

        Returns:
            ClientManager for the node, or None if not registered.
        """
        return self._connection_pool.get_client(node_id)

    def get_trainer(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        job_id: str | None = None,
    ) -> Trainer:
        """Get a Trainer instance connected to this hub.

        Creates a Trainer configured with a topology based on the model's
        parallel configuration and registered nodes.

        Args:
            model: DistributedModel to train.
            optimizer: DistributedOptimizer for parameter updates.
            job_id: Optional job ID (creates new job if not provided).

        Returns:
            Configured Trainer instance.

        Raises:
            ConfigurationError: If not enough nodes are registered.

        Example:
            >>> hub = Hub(HubConfig(port=50051))
            >>> hub.start()
            >>> # Register nodes...
            >>> trainer = hub.get_trainer(model, optimizer)
            >>> trainer.run(data_loader, epochs=10)
        """
        from distensor.core.exceptions import ConfigurationError
        from distensor.training import Trainer

        # Create job if not provided
        if job_id is None:
            job_id = self._job_registry.create(total_steps=1000)

        # Get parallel config from model
        config = model.parallel_config
        required_workers = config.total_workers

        # Get available nodes (prefer idle+non-stale, fall back to all)
        available = self._node_registry.get_available()
        nodes = available if available else self._node_registry.get_all()
        node_ids = [n.node_id for n in nodes]

        if len(node_ids) < required_workers:
            raise ConfigurationError(
                f"Not enough nodes: need {required_workers}, have {len(node_ids)}",
                {
                    "required": required_workers,
                    "available": len(node_ids),
                    "dp": config.data_parallel,
                    "tp": config.tensor_parallel,
                    "pp": config.pipeline_parallel,
                },
            )

        # Create topology assignment
        topology = self._topology_registry.assign(
            job_id=job_id,
            node_ids=node_ids[:required_workers],
            dp_degree=config.data_parallel,
            tp_degree=config.tensor_parallel,
            pp_degree=config.pipeline_parallel,
        )

        node_endpoints = {
            n.node_id: {"compute": n.endpoint, "p2p": getattr(n, "p2p_endpoint", "")} for n in nodes
        }

        # Create and return trainer
        return Trainer(
            model=model,
            optimizer=optimizer,
            topology=topology,
            node_endpoints=node_endpoints,
        )

    def start(self) -> None:
        """Start the hub server."""
        self._server.start()
        logger.info(f"Hub started on {self._config.host}:{self._config.port}")

        # Start background pruning thread
        self._prune_thread = threading.Thread(
            target=self._prune_loop,
            daemon=True,
        )
        self._prune_thread.start()

    def _prune_loop(self) -> None:
        """Background loop to prune stale nodes."""
        while not self._stop_event.is_set():
            pruned = self._node_registry.prune_stale()
            if pruned:
                logger.info(f"Pruned stale nodes: {pruned}")
            self._stop_event.wait(self._config.node_timeout_seconds / 2)

    def stop(self, grace: float = 5.0) -> None:
        """Stop the hub server.

        Args:
            grace: Grace period in seconds for ongoing requests.
        """
        logger.info("Stopping hub...")
        self._stop_event.set()
        self._connection_pool.close()
        self._server.stop(grace)
        logger.info("Hub stopped")

    def wait_for_termination(self) -> None:
        """Block until the hub is stopped."""
        self._stop_event.wait()


def main() -> None:
    """CLI entry point for distensor-hub."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="disTensor Hub - Orchestration Server")
    parser.add_argument(
        "--port",
        type=int,
        default=50051,
        help="Port to listen on (default: 50051)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable API key authentication",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="Maximum gRPC thread pool workers (default: 10)",
    )
    parser.add_argument(
        "--node-timeout",
        type=float,
        default=30.0,
        help="Node stale timeout in seconds (default: 30)",
    )
    args = parser.parse_args()

    config = HubConfig(
        port=args.port,
        host=args.host,
        auth_required=not args.no_auth,
        max_workers=args.max_workers,
        node_timeout_seconds=args.node_timeout,
    )

    hub = Hub(config)

    def handle_signal(signum: int, frame) -> None:
        del signum, frame
        hub.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    hub.start()
    logger.info("Hub ready. Press Ctrl+C to stop.")
    hub.wait_for_termination()


if __name__ == "__main__":
    main()
