"""Node gRPC server implementation."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
import time
import uuid
from concurrent import futures
from typing import TYPE_CHECKING

import grpc

from distensor.comm import (
    ClientConfig,
    ClientManager,
    Credentials,
    P2PConfig,
    P2PManager,
    load_credentials,
)
from distensor.comm.messages import make_version_header
from distensor.comm.p2p import discover_public_address
from distensor.node.compute import CPUBackend, CUDABackend, MPSBackend, detect_backend
from distensor.node.config import NodeConfig, TPSyncConfig
from distensor.node.control_channel import ControlChannelClient
from distensor.node.health import collect_health
from distensor.node.services.compute import ComputeServiceImpl
from distensor.node.services.p2p import P2PServiceImpl, SyncEventLogger
from distensor.proto import (
    HeartbeatNodeRequest,
    NodeRegistration,
    RegisterNodeRequest,
    UnregisterNodeRequest,
)
from distensor.proto.services_pb2_grpc import (
    add_P2PServiceServicer_to_server,
    add_WorkerServiceServicer_to_server,
)

if TYPE_CHECKING:
    from distensor.node.shard import ModelShard
    from distensor.sync.tp_sync import TPSyncExecutor

logger = logging.getLogger(__name__)


class TensorBuffer:
    """Thread-safe buffer for tensor data during sync operations.

    Provides storage and retrieval of activations and gradients
    during P2P tensor transfers between nodes.
    """

    def __init__(self) -> None:
        """Initialize tensor buffer."""
        self._lock = threading.Lock()
        self._activations: dict[str, bytes] = {}
        self._gradients: dict[str, bytes] = {}
        self._allreduce_chunks: dict[str, list[bytes]] = {}
        self._allgather_chunks: dict[str, dict[int, bytes]] = {}  # sync_id -> {rank: data}
        self._conditions: dict[str, threading.Condition] = {}

    def _get_condition(self, key: str) -> threading.Condition:
        """Get or create a condition variable for a key.

        Args:
            key: Key for the condition variable.

        Returns:
            Threading condition for the key.
        """
        with self._lock:
            if key not in self._conditions:
                self._conditions[key] = threading.Condition()
            return self._conditions[key]

    def store_activation(self, sync_id: str, data: bytes) -> None:
        """Store activation data.

        Args:
            sync_id: Sync operation ID.
            data: Activation tensor bytes.
        """
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            self._activations[sync_id] = data
            cond.notify_all()

    def get_activation(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get activation data, waiting if necessary.

        Args:
            sync_id: Sync operation ID.
            timeout: Maximum time to wait in seconds.

        Returns:
            Activation tensor bytes or None if timeout.
        """
        cond = self._get_condition(f"act_{sync_id}")
        with cond:
            if sync_id not in self._activations:
                cond.wait(timeout)
            return self._activations.pop(sync_id, None)

    def store_gradient(self, sync_id: str, data: bytes) -> None:
        """Store gradient data.

        Args:
            sync_id: Sync operation ID.
            data: Gradient tensor bytes.
        """
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            self._gradients[sync_id] = data
            cond.notify_all()

    def get_gradient(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get gradient data, waiting if necessary.

        Args:
            sync_id: Sync operation ID.
            timeout: Maximum time to wait in seconds.

        Returns:
            Gradient tensor bytes or None if timeout.
        """
        cond = self._get_condition(f"grad_{sync_id}")
        with cond:
            if sync_id not in self._gradients:
                cond.wait(timeout)
            return self._gradients.pop(sync_id, None)

    def add_allreduce_chunk(self, sync_id: str, data: bytes) -> None:
        """Add a chunk for allreduce.

        Args:
            sync_id: Sync operation ID.
            data: Tensor chunk bytes.
        """
        cond = self._get_condition(f"ar_{sync_id}")
        with cond:
            if sync_id not in self._allreduce_chunks:
                self._allreduce_chunks[sync_id] = []
            self._allreduce_chunks[sync_id].append(data)
            cond.notify_all()

    def get_allreduce_chunks(self, sync_id: str) -> list[bytes]:
        """Get all chunks for allreduce.

        Args:
            sync_id: Sync operation ID.

        Returns:
            List of tensor chunk bytes.
        """
        with self._lock:
            chunks = self._allreduce_chunks.pop(sync_id, [])
        if chunks:
            self.cleanup(sync_id)
        return chunks

    def get_allreduce_chunk(self, sync_id: str, timeout: float = 30.0) -> bytes | None:
        """Get a single allreduce chunk, waiting if necessary.

        This is used by ring-based allreduce implementations that send one
        chunk per (step, sender, receiver) and need to wait for arrival.

        Args:
            sync_id: Sync operation ID.
            timeout: Maximum time to wait in seconds.

        Returns:
            Chunk bytes or None if timeout.
        """
        cond = self._get_condition(f"ar_{sync_id}")
        deadline = time.time() + timeout
        with cond:
            while True:
                chunks = self._allreduce_chunks.get(sync_id, [])
                if chunks:
                    return chunks.pop(0)
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                cond.wait(remaining)

    def store_allgather_chunk(self, sync_id: str, rank: int, data: bytes) -> None:
        """Store a chunk for AllGather with rank information.

        Args:
            sync_id: Sync operation ID.
            rank: Source rank of the chunk.
            data: Tensor chunk bytes.
        """
        cond = self._get_condition(f"ag_{sync_id}")
        with cond:
            if sync_id not in self._allgather_chunks:
                self._allgather_chunks[sync_id] = {}
            self._allgather_chunks[sync_id][rank] = data
            cond.notify_all()

    def get_allgather_chunks(
        self,
        sync_id: str,
        expected_ranks: int,
        timeout: float = 30.0,
    ) -> dict[int, bytes] | None:
        """Get AllGather chunks, waiting for all ranks.

        Args:
            sync_id: Sync operation ID.
            expected_ranks: Number of ranks to wait for (excluding self).
            timeout: Maximum time to wait in seconds.

        Returns:
            Dict mapping rank to tensor bytes, or None if timeout.
        """
        cond = self._get_condition(f"ag_{sync_id}")
        deadline = time.time() + timeout
        with cond:
            while True:
                chunks = self._allgather_chunks.get(sync_id, {})
                if len(chunks) >= expected_ranks:
                    result = self._allgather_chunks.pop(sync_id, {})
                    self.cleanup(sync_id)
                    return result
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                cond.wait(remaining)

    def cleanup(self, sync_id: str) -> None:
        """Remove condition vars and chunk entries for a given sync_id.

        Should be called after a sync operation completes to prevent unbounded
        memory growth from accumulated condition variables and chunk buffers.

        Args:
            sync_id: Sync operation ID to clean up.
        """
        with self._lock:
            # Remove condition variables for all prefixes
            for prefix in ("act_", "grad_", "ar_", "ag_"):
                self._conditions.pop(f"{prefix}{sync_id}", None)
            # Remove any leftover chunk entries
            self._allreduce_chunks.pop(sync_id, None)
            self._allgather_chunks.pop(sync_id, None)

    def clear(self) -> None:
        """Remove all entries from all internal dicts.

        Useful for resetting the buffer between jobs or during shutdown.
        """
        with self._lock:
            self._activations.clear()
            self._gradients.clear()
            self._allreduce_chunks.clear()
            self._allgather_chunks.clear()
            self._conditions.clear()


class Node:
    """disTensor compute node.

    A compute node in the mesh that:
    - Connects to the hub and registers itself
    - Receives and holds model shards
    - Executes forward/backward passes
    - Participates in P2P tensor transfers

    Uses distensor.comm for:
    - ClientManager for hub communication
    - P2PManager for peer-to-peer tensor transfers with NAT traversal
    - Credentials for authentication
    - TLSConfig for secure connections

    Example:
        node = Node(NodeConfig(hub_endpoint="localhost:50051"))
        node.start()
        node.wait_for_termination()
    """

    def __init__(self, config: NodeConfig | None = None) -> None:
        """Initialize the node.

        Args:
            config: Node configuration.
        """
        self._config = config or NodeConfig()
        self._node_id = self._config.node_id or f"node_{uuid.uuid4().hex[:8]}"

        # Load credentials from config, env, or file
        self._credentials: Credentials | None = load_credentials(self._config.api_key)

        # Detect compute backend
        self._backend = self._detect_backend()

        # Shared resources
        self._buffer = TensorBuffer()
        self._shards: dict[str, ModelShard] = {}
        self._event_logger = SyncEventLogger(self._node_id)

        # P2P manager for peer connections with NAT traversal
        p2p_config = self._config.p2p_config or P2PConfig()
        self._p2p_manager = P2PManager(p2p_config)

        # Discover public address via STUN for NAT traversal
        stun_servers = p2p_config.stun_servers if p2p_config else ("stun.l.google.com:19302",)
        public_addr = discover_public_address(
            p2p_port=self._config.p2p_port,
            stun_servers=stun_servers,
        )
        self._public_endpoint = public_addr or ""
        if self._public_endpoint:
            logger.info(f"STUN discovery: public endpoint = {self._public_endpoint}")
        else:
            logger.info("STUN discovery: no public address found (LAN mode)")

        # Services
        self._compute_service = ComputeServiceImpl(
            node_id=self._node_id,
            buffer=self._buffer,
            shards=self._shards,
            device=str(self._backend.device),
            event_logger=self._event_logger,
            backend=self._backend,
        )
        self._p2p_service = P2PServiceImpl(
            node_id=self._node_id,
            buffer=self._buffer,
            event_logger=self._event_logger,
        )

        # gRPC servers
        self._server = self._create_server()
        self._p2p_server = self._create_p2p_server()

        # Hub connection via ClientManager
        self._hub_client: ClientManager | None = None

        # TP sync configuration per job
        self._tp_sync_configs: dict[str, TPSyncConfig] = {}  # job_id -> config
        self._tp_peer_managers: dict[
            str, dict[int, ClientManager]
        ] = {}  # job_id -> {tp_rank -> manager}
        self._tp_executors: dict[str, TPSyncExecutor] = {}  # job_id -> executor

        # Control
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        # Hub→worker reverse control tunnel (ADR-0006). Initialised on
        # _connect_to_hub once the channel is up.
        self._control_channel: ControlChannelClient | None = None

    def _detect_backend(self):
        """Detect and initialize compute backend.

        Returns:
            Compute backend instance.
        """
        device = self._config.device
        if device == "auto":
            return detect_backend()

        if device == "cuda":
            return CUDABackend(device_index=self._config.device_index)
        elif device == "mlx":
            from distensor.node.compute.mlx_backend import MLXBackend

            return MLXBackend()
        elif device == "mps":
            return MPSBackend()
        else:
            return CPUBackend()

    def _create_server(self) -> grpc.Server:
        """Create the main gRPC server.

        Returns:
            Configured gRPC server.
        """
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        add_WorkerServiceServicer_to_server(self._compute_service, server)
        server.add_insecure_port(f"[::]:{self._config.port}")
        return server

    def _create_p2p_server(self) -> grpc.Server:
        """Create the P2P gRPC server.

        Returns:
            Configured gRPC server.
        """
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_P2PServiceServicer_to_server(self._p2p_service, server)
        server.add_insecure_port(f"[::]:{self._config.p2p_port}")
        return server

    @property
    def node_id(self) -> str:
        """Get the node ID."""
        return self._node_id

    @property
    def backend(self):
        """Get the compute backend."""
        return self._backend

    @property
    def shards(self) -> dict[str, ModelShard]:
        """Get loaded model shards."""
        return self._shards

    @property
    def compute_service(self) -> ComputeServiceImpl:
        """Get the compute service."""
        return self._compute_service

    @property
    def event_logger(self) -> SyncEventLogger:
        """Get the sync event logger."""
        return self._event_logger

    @property
    def p2p_manager(self) -> P2PManager:
        """Get the P2P connection manager for peer connections."""
        return self._p2p_manager

    @property
    def credentials(self) -> Credentials | None:
        """Get the authentication credentials."""
        return self._credentials

    def configure_tp_sync(self, job_id: str, config: TPSyncConfig) -> TPSyncExecutor | None:
        """Configure TP synchronization for a job.

        Creates TPSyncExecutor with P2P managers for distributed AllReduce.
        Should be called before loading model shards that require TP sync.

        Args:
            job_id: The training job ID.
            config: TP sync configuration with peer endpoints.

        Returns:
            TPSyncExecutor instance if TP is enabled (tp_degree > 1), else None.
        """
        from distensor.sync.groups import TPGroup, WorkerPosition
        from distensor.sync.tp_sync import TPSyncExecutor

        # Store config
        self._tp_sync_configs[job_id] = config

        if not config.enabled or config.tp_degree <= 1:
            logger.debug(f"TP sync disabled for job {job_id} (tp_degree={config.tp_degree})")
            return None

        # Create P2P connections using connection factory (NAT-aware)
        from distensor.comm.connection_factory import P2PConnectionFactory, PeerEndpoint

        factory = P2PConnectionFactory()
        p2p_managers: dict[int, ClientManager] = {}
        for tp_rank, endpoint in config.peer_endpoints.items():
            if tp_rank != config.tp_rank:
                public = config.peer_public_endpoints.get(tp_rank, "")
                peer_endpoint = PeerEndpoint(
                    private_address=endpoint,
                    public_address=public,
                )
                manager = factory.get_client_manager(
                    f"tp_{config.dp_rank}_{config.pp_stage}_{tp_rank}",
                    peer_endpoint,
                )
                p2p_managers[tp_rank] = manager
                logger.debug(
                    f"P2P connection for TP peer rank={tp_rank}: "
                    f"private={endpoint}, public={public or '(none)'}"
                )

        self._tp_peer_managers[job_id] = p2p_managers

        # Create TPGroup using existing groups module
        workers = tuple(
            WorkerPosition(
                worker_id=f"tp_{config.dp_rank}_{config.pp_stage}_{r}",
                dp_rank=config.dp_rank,
                tp_rank=r,
                pp_stage=config.pp_stage,
            )
            for r in range(config.tp_degree)
        )
        tp_group = TPGroup(
            dp_rank=config.dp_rank,
            pp_stage=config.pp_stage,
            workers=workers,
        )

        # Create TPSyncExecutor with P2P managers
        executor = TPSyncExecutor(
            tp_group=tp_group,
            p2p_managers=p2p_managers,
            my_rank=config.tp_rank,
            tensor_buffer=self._buffer,
        )
        self._tp_executors[job_id] = executor

        logger.info(
            f"Configured TP sync for job {job_id}: rank={config.tp_rank}/{config.tp_degree}, "
            f"peers={list(p2p_managers.keys())}"
        )
        return executor

    def get_tp_executor(self, job_id: str) -> TPSyncExecutor | None:
        """Get the TPSyncExecutor for a job.

        Args:
            job_id: The training job ID.

        Returns:
            TPSyncExecutor if configured, else None.
        """
        return self._tp_executors.get(job_id)

    def start(self) -> None:
        """Start the node."""
        # Log startup banner
        backend_name = self._backend.__class__.__name__
        logger.info("=" * 60)
        logger.info(f"disTensor Node Starting: {self._node_id}")
        logger.info("=" * 60)
        logger.info(f"  Hub endpoint:    {self._config.hub_endpoint}")
        logger.info(f"  Compute port:    {self._config.port}")
        logger.info(f"  P2P port:        {self._config.p2p_port}")
        logger.info(f"  Backend:         {backend_name}")
        logger.info(f"  Device:          {self._backend.device}")

        # Apply memory fraction if configured
        if self._config.gpu_memory_fraction < 1.0:
            self._backend.set_memory_fraction(self._config.gpu_memory_fraction)
            logger.info(f"  GPU mem fraction: {self._config.gpu_memory_fraction:.0%}")

        # Start gRPC servers
        self._server.start()
        self._p2p_server.start()
        logger.info(
            f"gRPC servers started (compute:{self._config.port}, p2p:{self._config.p2p_port})"
        )

        # Connect to hub
        self._connect_to_hub()

        # Start heartbeat thread
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
        )
        self._heartbeat_thread.start()
        logger.info(
            f"Heartbeat thread started (interval: {self._config.heartbeat_interval_seconds}s)"
        )

    def _connect_to_hub(self) -> None:
        """Connect to the hub and register using ClientManager from distensor.comm."""
        logger.info(f"Connecting to hub at {self._config.hub_endpoint}...")
        try:
            # Build client config with TLS and credentials
            client_config = ClientConfig(
                endpoint=self._config.hub_endpoint,
                timeout_seconds=30.0,
                tls_config=self._config.tls_config,
                insecure=self._config.insecure,
            )

            self._hub_client = ClientManager(
                config=client_config,
                credentials=self._credentials,
            )

            # Log connection info
            tls_status = "insecure" if self._config.insecure else "TLS"
            auth_status = "with API key" if self._credentials else "no auth"
            logger.info(f"Hub connection established ({tls_status}, {auth_status})")

            # Register with hub via MeshService.RegisterNode RPC.
            registered = self._register_with_hub()
            # Only open the reverse control tunnel after a successful
            # registration. A node rejected for version mismatch / id
            # collision must NOT open a stream — the hub would accept it
            # but have no registry entry to route hub-side calls against,
            # creating a phantom worker that's not visible anywhere.
            if registered:
                self._start_control_channel()

        except Exception as e:
            logger.error(f"Failed to connect to hub at {self._config.hub_endpoint}: {e}")

    def _register_with_hub(self) -> bool:
        """Register this node with the hub MeshService.

        Includes protocol and distensor version in the registration request
        for compatibility verification by the hub. Returns ``True`` iff the
        hub accepted the registration; callers gate post-registration setup
        (e.g. opening the reverse control tunnel) on that result.
        """
        if self._hub_client is None:
            return False

        # Advertise resolution: explicit NodeConfig overrides win, then the
        # legacy DISTENSOR_NODE_HOST env var, then the OS hostname, then the
        # node id as a last resort. Compute and P2P share the host but can
        # have independent ports — the common case is a container with both
        # internal ports mapped to different external ports.
        hostname = (
            self._config.advertise_host
            or os.environ.get("DISTENSOR_NODE_HOST")
            or os.environ.get("HOSTNAME")
            or self._node_id
        )
        compute_port = self._config.advertise_port or self._config.port
        p2p_port = self._config.advertise_p2p_port or self._config.p2p_port
        endpoint = f"{hostname}:{compute_port}"
        p2p_endpoint = f"{hostname}:{p2p_port}"

        backend_name = self._backend.__class__.__name__.lower()
        compute_backend = "cpu"
        if "cuda" in backend_name:
            compute_backend = "cuda"
        elif "mps" in backend_name:
            compute_backend = "mps"

        gpu_type = getattr(self._config, "gpu_type", "unknown")
        gpu_memory = getattr(self._config, "gpu_memory_gb", 0.0)

        # Get version header with protocol and distensor versions
        version_header = make_version_header()

        logger.info(f"Registering with hub as '{self._node_id}'...")
        logger.debug(f"  Endpoint: {endpoint}")
        logger.debug(f"  P2P endpoint: {p2p_endpoint}")
        logger.debug(f"  Public endpoint: {self._public_endpoint or '(none)'}")
        logger.debug(f"  Backend: {compute_backend}, GPU: {gpu_type} ({gpu_memory}GB)")
        logger.debug(
            f"  Version: distensor={version_header.distensor_version}, "
            f"protocol={version_header.protocol_version:#x}"
        )

        req = RegisterNodeRequest(
            version=version_header,
            node=NodeRegistration(
                node_id=self._node_id,
                endpoint=endpoint,
                p2p_endpoint=p2p_endpoint,
                public_endpoint=self._public_endpoint,
                gpu_type=gpu_type,
                gpu_memory_gb=float(gpu_memory),
                compute_backend=compute_backend,
                region=self._config.region,
                status="idle",
                capabilities=dict(self._config.labels),
            ),
        )
        resp = self._hub_client.mesh.register_node(req)
        if not resp.success:
            error_msg = resp.error.message if resp.error else "unknown error"
            logger.error(f"Registration failed: {error_msg}")
            # Log version mismatch details if present
            if resp.error and resp.error.details:
                for key, value in resp.error.details.items():
                    logger.error(f"  {key}: {value}")
            return False
        logger.info(f"✓ Registered successfully: {self._node_id} @ {endpoint}")
        logger.info(f"  P2P endpoint: {p2p_endpoint}")
        logger.info("  Status: idle, ready for work")
        return True

    def _start_control_channel(self) -> None:
        """Open the worker-initiated reverse control tunnel (ADR-0006)."""
        if self._hub_client is None:
            return
        from distensor.proto.services_pb2_grpc import MeshServiceStub

        channel = self._hub_client._ensure_channel()
        stub = MeshServiceStub(channel)
        metadata = self._hub_client._get_metadata()
        self._control_channel = ControlChannelClient(
            node_id=self._node_id,
            stub=stub,
            compute_service=self._compute_service,
            metadata=metadata,
            reconnect_initial_seconds=self._config.reconnect_interval_seconds,
        )
        self._control_channel.start()
        logger.info("Reverse control channel started")

    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to hub.

        Each heartbeat carries a WorkerMetrics snapshot (memory utilization,
        bytes allocated by the compute backend) so the cloud console and
        provider dashboards can render live device telemetry. A WorkerHealth
        payload is also included with the result of diagnostic health checks.
        """
        while not self._stop_event.is_set():
            if self._hub_client is not None:
                try:
                    metrics = self._collect_worker_metrics()
                    health = collect_health(
                        hub_endpoint=self._config.hub_endpoint,
                        hub_connected=True,
                    )
                    self._hub_client.mesh.heartbeat_node(
                        HeartbeatNodeRequest(
                            version=make_version_header(),
                            node_id=self._node_id,
                            status="idle",
                            metrics=metrics,
                            health=health,
                        )
                    )
                except Exception as e:
                    logger.warning(f"Heartbeat failed: {e}")

            self._stop_event.wait(self._config.heartbeat_interval_seconds)

    def _collect_worker_metrics(self):
        """Snapshot the local backend's memory + utilization for telemetry.

        Memory is read from the active compute backend. CPU is sampled via
        psutil when the worker extra is installed (a non-blocking sample
        with ``interval=None`` so the heartbeat path stays fast). GPU
        utilization is intentionally left as 0.0: there is no portable
        cross-backend API (NVML/MPS/MLX disagree), so reporting a real
        zero is more honest than a guess. Frontends should treat 0.0 GPU
        as "unknown" rather than "idle".
        """
        from distensor.proto import WorkerMetrics

        mem_alloc = int(self._backend.memory_allocated())
        mem_total = int(self._backend.capabilities().memory_total_bytes)
        mem_util = (mem_alloc / mem_total) if mem_total > 0 else 0.0

        cpu_util = 0.0
        try:
            import psutil

            # interval=None returns the value computed since the last call;
            # the first call always reports 0.0 which is fine for telemetry.
            cpu_util = psutil.cpu_percent(interval=None) / 100.0
        except ImportError:
            pass

        return WorkerMetrics(
            gpu_utilization=0.0,
            memory_utilization=float(mem_util),
            memory_allocated_bytes=mem_alloc,
            cpu_utilization=float(cpu_util),
        )

    def stop(self, grace: float = 5.0) -> None:
        """Stop the node.

        Args:
            grace: Grace period for ongoing operations.
        """
        logger.info(f"Stopping node {self._node_id}...")
        self._stop_event.set()

        # Stop reverse control tunnel before tearing down the hub channel
        # so its writer wakes from the outbox queue and exits cleanly.
        if self._control_channel is not None:
            with contextlib.suppress(Exception):
                self._control_channel.stop()
            self._control_channel = None

        # Close hub connection (uses ClientManager from distensor.comm)
        if self._hub_client is not None:
            with contextlib.suppress(Exception):
                self._hub_client.mesh.unregister_node(UnregisterNodeRequest(node_id=self._node_id))
                self._hub_client.close()

        # Close P2P connections (uses P2PManager from distensor.comm)
        self._p2p_manager.close_all()

        # Stop servers
        self._server.stop(grace)
        self._p2p_server.stop(grace)
        logger.info(f"Node {self._node_id} stopped")

    def wait_for_termination(self) -> None:
        """Block until the node is stopped."""
        self._stop_event.wait()


def main() -> None:
    """CLI entry point for distensor-node."""
    import argparse
    import os

    from distensor.core.logging import configure_logging

    configure_logging()

    parser = argparse.ArgumentParser(description="disTensor Node - Compute Node")
    parser.add_argument(
        "--hub",
        type=str,
        default="localhost:50051",
        help="Hub endpoint (default: localhost:50051)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=50052,
        help="Compute service port (default: 50052)",
    )
    parser.add_argument(
        "--p2p-port",
        type=int,
        default=50053,
        help="P2P service port (default: 50053)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "rocm", "mlx", "mps", "cpu"],
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--node-id",
        type=str,
        default=None,
        help="Node ID (default: auto-generated)",
    )
    parser.add_argument(
        "--gpu-type",
        type=str,
        default=os.environ.get("GPU_TYPE", "unknown"),
        help="GPU type name, e.g., A100, M2 (default: from GPU_TYPE env or 'unknown')",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=float(os.environ.get("GPU_MEMORY_GB", "0")),
        help="GPU memory in GB (default: from GPU_MEMORY_GB env or 0)",
    )
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=0.9,
        help="GPU memory fraction to use (default: 0.9)",
    )
    parser.add_argument(
        "--tls-cert",
        type=str,
        default=None,
        help="Path to TLS client certificate",
    )
    parser.add_argument(
        "--tls-ca",
        type=str,
        default=None,
        help="Path to TLS CA certificate",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("DISTENSOR_API_KEY"),
        help="API key for authentication (or set DISTENSOR_API_KEY env)",
    )
    args = parser.parse_args()

    # Build config using from_tls_paths if TLS paths provided
    if args.tls_cert or args.tls_ca:
        config = NodeConfig.from_tls_paths(
            hub_endpoint=args.hub,
            cert_path=args.tls_cert,
            ca_path=args.tls_ca,
            port=args.port,
            p2p_port=args.p2p_port,
            device=args.device,
            node_id=args.node_id,
            gpu_type=args.gpu_type,
            gpu_memory_gb=args.gpu_memory_gb,
            gpu_memory_fraction=args.gpu_memory_fraction,
            api_key=args.api_key,
        )
    else:
        config = NodeConfig(
            hub_endpoint=args.hub,
            port=args.port,
            p2p_port=args.p2p_port,
            device=args.device,
            node_id=args.node_id,
            gpu_type=args.gpu_type,
            gpu_memory_gb=args.gpu_memory_gb,
            gpu_memory_fraction=args.gpu_memory_fraction,
            api_key=args.api_key,
        )

    node = Node(config)

    def handle_signal(signum, frame):
        del signum, frame
        logger.info("Received shutdown signal...")
        node.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    node.start()
    logger.info("-" * 60)
    logger.info("Node ready and waiting for work. Press Ctrl+C to stop.")
    logger.info("-" * 60)
    node.wait_for_termination()


if __name__ == "__main__":
    main()
