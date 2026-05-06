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
    from distensor.hub.planner import ModelSpecs, PlannerResult
    from distensor.hub.registry.base import NodeRegistryInterface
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

        # Cloud storage resources (only set when using HybridNodeRegistry)
        self._db_engine = None
        self._redis_client = None
        self._session_factory = None

        # Registries - use HybridNodeRegistry for production (Redis + Postgres)
        # or in-memory NodeRegistry for development/testing
        self._node_registry: NodeRegistryInterface = self._create_node_registry()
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

    def _create_node_registry(self) -> NodeRegistryInterface:
        """Create the appropriate node registry based on configuration.

        Returns HybridNodeRegistry (Redis + Postgres) when cloud storage is
        configured, otherwise returns in-memory NodeRegistry.

        Returns:
            Node registry instance.
        """
        if not self._config.use_hybrid_registry:
            logger.info("Using in-memory NodeRegistry (no cloud storage configured)")
            return NodeRegistry(stale_timeout=self._config.node_timeout_seconds)

        # Import cloud dependencies only when needed.
        # This only happens when the hub is configured to use cloud storage in the cloud for
        # production mode.
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker

            from distensor.cloud.cache.redis_client import RedisClient
            from distensor.cloud.registry.hybrid import HybridNodeRegistry
        except ImportError as e:
            logger.warning(f"Cloud dependencies not available: {e}")
            logger.warning("Falling back to in-memory NodeRegistry")
            return NodeRegistry(stale_timeout=self._config.node_timeout_seconds)

        # Create database session
        logger.info(f"Connecting to database: {self._config.database_url}")
        engine = create_engine(self._config.database_url)
        self._db_engine = engine
        Session = sessionmaker(bind=engine, expire_on_commit=False)
        self._session_factory = Session

        # Create Redis client
        logger.info(f"Connecting to Redis: {self._config.redis_url}")
        self._redis_client = RedisClient(self._config.redis_url)

        if not self._redis_client.ping():
            logger.error("Failed to connect to Redis")
            raise RuntimeError("Redis connection failed")

        logger.info("Using HybridNodeRegistry (Redis + Postgres)")
        return HybridNodeRegistry(
            session_factory=Session,
            redis=self._redis_client,
            stale_timeout=self._config.node_timeout_seconds,
        )

    def _build_auth_validator(self):
        """Build an API key validator backed by the cloud database.

        When the hub has a database connection (cloud mode), returns a
        validator that checks keys against the APIKey table via AuthService.
        Otherwise returns None (HubAuthInterceptor falls back to format-only).
        """
        if self._session_factory is None:
            return None

        from distensor.cloud.services.auth import AuthService

        session_factory = self._session_factory

        def _validate(key: str) -> tuple[bool, str | None, str | None]:
            session = session_factory()
            try:
                auth_svc = AuthService(session, redis=self._redis_client)
                result = auth_svc.validate_api_key(key)
                return result.success, result.user_id, result.provider_id
            except Exception:
                logger.warning("Auth validation error", exc_info=True)
                return False, None, None
            finally:
                session.close()

        logger.info("Hub auth validator wired to cloud database")
        return _validate

    def _create_server(self) -> grpc.Server:
        """Create and configure the gRPC server."""
        # Create interceptors
        interceptors: list[grpc.ServerInterceptor] = []
        if self._config.auth_required:
            validator = self._config.auth_validator or self._build_auth_validator()
            interceptors.append(
                HubAuthInterceptor(
                    validator=validator,
                )
            )

        # Create server
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=self._config.max_workers),
            interceptors=interceptors,
        )

        # Add services. Pass redis to MeshServiceImpl so heartbeat metrics
        # are persisted to the worker_metrics:* time-series and worker
        # events are published for the cloud console live dashboards.
        # _redis_client is always set in __init__ (None unless the hybrid
        # registry was constructed). When cloud mode is configured but the
        # client failed to bind, _create_node_registry() raises before we
        # reach this point, so reaching here with redis=None means a pure
        # in-memory deployment — log it explicitly so missing dashboards
        # are not silently surprising.
        if self._config.use_hybrid_registry and self._redis_client is None:
            logger.warning(
                "Hybrid registry requested but Redis client is unset; "
                "worker metrics and pub/sub events will not be published."
            )
        # Capture the MeshServiceImpl instance so the server lifecycle can
        # start/stop its background lease reaper (audit item #20). When a
        # Redis client is present, MeshServiceImpl auto-selects
        # RedisMeshLeaseStore internally; either way the reaper flips
        # orphaned "busy" workers back to "idle" after their lease expires.
        self._mesh_service = MeshServiceImpl(
            self._node_registry,
            self._connection_pool,
            self._config,
            redis=self._redis_client,
        )
        # Reverse-tunnel router shared with SyncServiceImpl so dashboard /
        # admin fan-outs can reach NAT'd workers (ADR-0006).
        self._control_router = self._mesh_service.control_router
        add_MeshServiceServicer_to_server(self._mesh_service, server)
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
            SyncServiceImpl(
                self._topology_registry,
                self._connection_pool,
                node_registry=self._node_registry,
                control_router=self._control_router,
            ),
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
    def node_registry(self) -> NodeRegistryInterface:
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

    def get_trainer_with_planner(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer,
        job_id: str | None = None,
        target_global_batch: int | None = None,
    ) -> Trainer:
        """Get a Trainer using the planner to derive parallelism.

        Unlike `get_trainer()`, this method uses the mesh planner to:
        - Derive DP/TP/PP from available nodes and model specs
        - Prefer homogeneous TP/PP groups
        - Recommend achievable batch sizes

        Args:
            model: DistributedModel to train.
            optimizer: DistributedOptimizer for parameter updates.
            job_id: Optional job ID (creates new job if not provided).
            target_global_batch: Optional target global batch size.

        Returns:
            Configured Trainer instance with planner-derived parallelism.

        Raises:
            ConfigurationError: If no feasible configuration exists.

        Example:
            >>> hub = Hub(HubConfig(port=50051))
            >>> hub.start()
            >>> # Register nodes...
            >>> trainer = hub.get_trainer_with_planner(model, optimizer, target_global_batch=256)
            >>> trainer.run(data_loader, epochs=10)
        """
        from distensor.core.exceptions import ConfigurationError
        from distensor.hub.planner import (
            ModelSpecs,
            format_planner_result,
            plan_parallelism,
        )
        from distensor.hub.registry.topology import format_dp_replicas, format_topology_assignment
        from distensor.training import Trainer

        # Create job if not provided
        if job_id is None:
            job_id = self._job_registry.create(total_steps=1000)

        # Get available nodes (prefer idle+non-stale, fall back to all)
        available = self._node_registry.get_available()
        nodes = available if available else self._node_registry.get_all()

        if not nodes:
            raise ConfigurationError(
                "No nodes available for planning",
                {"available": 0},
            )

        # Build model specs from the distributed model
        # Extract model parameters - use model's num_params if available
        num_params = getattr(model, "num_params", None)
        if num_params is None:
            # Fallback: estimate from model
            num_params = sum(p.numel() for p in model.parameters())

        # Get dtype from model config or default
        dtype = getattr(model, "dtype", "bf16")
        if hasattr(dtype, "name"):
            dtype = dtype.name.lower().replace("float", "fp")

        # Get optimizer strategy from model's parallel config
        optimizer_strategy = model.parallel_config.optimizer_strategy

        model_specs = ModelSpecs(
            num_params=num_params,
            dtype=str(dtype) if dtype else "bf16",
            optimizer_strategy=optimizer_strategy,
            activation_checkpointing=getattr(model, "activation_checkpointing", False),
            hidden_size=getattr(model, "hidden_size", 4096),
            num_layers=getattr(model, "num_layers", 32),
            sequence_length=getattr(model, "max_seq_length", 2048),
        )

        # Run the planner
        planner_result = plan_parallelism(
            nodes=nodes,
            model_specs=model_specs,
            target_global_batch=target_global_batch,
        )

        # Log planner decisions
        logger.info(format_planner_result(planner_result))

        if not planner_result.feasible:
            raise ConfigurationError(
                "No feasible parallelism configuration found",
                {"issues": planner_result.issues},
            )

        # Use planner's placement for topology assignment
        config = planner_result.parallel_config
        placement = planner_result.placement

        topology = self._topology_registry.assign_with_placement(
            job_id=job_id,
            node_ids=placement.node_order,
            dp_degree=config.data_parallel,
            tp_degree=config.tensor_parallel,
            pp_degree=config.pipeline_parallel,
        )

        logger.info(format_topology_assignment(job_id=job_id, assignment=topology))
        logger.info(format_dp_replicas(topology))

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

    def plan_parallelism(
        self,
        model_specs: ModelSpecs,
        target_global_batch: int | None = None,
    ) -> PlannerResult:
        """Plan parallelism configuration without creating a trainer.

        Useful for inspecting planner decisions before committing.

        Args:
            model_specs: Model specifications for memory estimation.
            target_global_batch: Optional target global batch size.

        Returns:
            PlannerResult with configuration and recommendations.

        Raises:
            ConfigurationError: If no feasible configuration exists.
        """
        from distensor.core.exceptions import ConfigurationError
        from distensor.hub.planner import (
            format_planner_result,
            plan_parallelism,
        )

        # Get available nodes
        available = self._node_registry.get_available()
        nodes = available if available else self._node_registry.get_all()

        if not nodes:
            raise ConfigurationError(
                "No nodes available for planning",
                {"available": 0},
            )

        result = plan_parallelism(
            nodes=nodes,
            model_specs=model_specs,
            target_global_batch=target_global_batch,
        )

        logger.info(format_planner_result(result))
        return result

    def start(self) -> None:
        """Start the hub server."""
        try:
            from distensor.cloud.observability.tracing import (
                init_telemetry,
                instrument_grpc_server,
            )

            init_telemetry()
            instrument_grpc_server(self._server)
        except ImportError:
            pass

        self._server.start()
        logger.info(f"Hub started on {self._config.host}:{self._config.port}")

        # Start background pruning thread
        self._prune_thread = threading.Thread(
            target=self._prune_loop,
            daemon=True,
        )
        self._prune_thread.start()

        # Start the mesh lease reaper (audit item #20). Sweeps past-due
        # allocation leases at a cadence tied to the configured
        # node_timeout_seconds — same rhythm as the node-pruning loop, so
        # a worker that never sent ReleaseAllocation and whose lease has
        # expired gets reclaimed on the next tick rather than staying
        # "busy" forever.
        self._mesh_service.start_lease_reaper(
            interval_seconds=max(self._config.node_timeout_seconds / 2, 5.0)
        )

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
        # Signal the lease reaper before tearing down the gRPC server so
        # its thread has a chance to drain one last sweep and exit while
        # the registry is still healthy. ``_mesh_service`` is set during
        # ``_build_server``; defend against a ``stop()`` on a partially-
        # constructed hub (tests).
        import contextlib

        with contextlib.suppress(AttributeError):
            self._mesh_service.stop_lease_reaper(join_timeout=grace)
        self._connection_pool.close()
        self._server.stop(grace)

        # Clean up cloud resources if using HybridNodeRegistry
        if self._redis_client is not None:
            self._redis_client.close()
            logger.debug("Closed Redis connection")
        if self._db_engine is not None:
            self._db_engine.dispose()
            logger.debug("Disposed database engine")

        try:
            from distensor.cloud.observability.tracing import shutdown_telemetry

            shutdown_telemetry()
        except ImportError:
            pass

        logger.info("Hub stopped")

    def wait_for_termination(self) -> None:
        """Block until the hub is stopped."""
        self._stop_event.wait()


def main() -> None:
    """CLI entry point for distensor-hub.

    Example:
        >>> # Run via module entry point:
        >>> # python -m distensor.hub --port 50051 --no-auth
    """
    import argparse
    import os

    from distensor.core.logging import configure_logging

    configure_logging()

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
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="PostgreSQL URL for HybridNodeRegistry (or set DATABASE_URL env var)",
    )
    parser.add_argument(
        "--redis-url",
        type=str,
        default=None,
        help="Redis URL for HybridNodeRegistry (or set REDIS_URL env var)",
    )
    parser.add_argument(
        "--tls-cert",
        type=str,
        default=None,
        help="Path to PEM certificate for TLS termination on the gRPC port. "
        "When set together with --tls-key the hub binds add_secure_port and "
        "stops accepting plaintext connections. (or DISTENSOR_HUB_TLS_CERT_PATH env var)",
    )
    parser.add_argument(
        "--tls-key",
        type=str,
        default=None,
        help="Path to PEM private key for TLS termination. Required when --tls-cert "
        "is set. (or DISTENSOR_HUB_TLS_KEY_PATH env var)",
    )
    args = parser.parse_args()

    # Support both CLI args and environment variables for cloud storage
    database_url = args.database_url or os.environ.get("DATABASE_URL")
    redis_url = args.redis_url or os.environ.get("REDIS_URL")
    tls_cert_path = args.tls_cert or os.environ.get("DISTENSOR_HUB_TLS_CERT_PATH")
    tls_key_path = args.tls_key or os.environ.get("DISTENSOR_HUB_TLS_KEY_PATH")

    tls_config = None
    if tls_cert_path or tls_key_path:
        if not (tls_cert_path and tls_key_path):
            parser.error("--tls-cert and --tls-key must be set together")
        from pathlib import Path

        from distensor.comm.security import TLSConfig

        tls_config = TLSConfig(
            certificate_chain_path=Path(tls_cert_path),
            private_key_path=Path(tls_key_path),
        )

    config = HubConfig(
        port=args.port,
        host=args.host,
        auth_required=not args.no_auth,
        max_workers=args.max_workers,
        node_timeout_seconds=args.node_timeout,
        database_url=database_url,
        redis_url=redis_url,
        tls_config=tls_config,
    )

    hub = Hub(config)

    def handle_signal(signum: int, frame) -> None:
        """Handle termination signals for graceful hub shutdown.

        Args:
            signum: Signal number (e.g., SIGINT, SIGTERM).
            frame: Current stack frame (unused).
        """
        del signum, frame
        hub.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    hub.start()
    logger.info("Hub ready. Press Ctrl+C to stop.")
    hub.wait_for_termination()


if __name__ == "__main__":
    main()
