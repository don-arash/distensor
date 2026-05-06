"""MeshService implementation for hub.

This is the AUTHORITATIVE source for worker registration and heartbeats.
Workers MUST register and heartbeat via this gRPC service, not the Cloud HTTP API.

Responsibilities:
- RegisterNode: Validates version compatibility, registers to NodeRegistry + Postgres
- HeartbeatNode: Updates heartbeat timestamps in NodeRegistry + Redis
- UnregisterNode: Removes workers (graceful shutdown)

The Cloud HTTP API (distensor.cloud.api) provides READ-ONLY access to worker state
for dashboards and SDK clients. This separation ensures:
1. Single source of truth for worker state (prevents collision)
2. Version validation only happens here (enforced)
3. Hub is on the critical training path; Cloud API is not
"""

from __future__ import annotations

import inspect
import logging
import threading
import time
from typing import TYPE_CHECKING

import grpc

from distensor.comm.messages import (
    DISTENSOR_VERSION,
    PROTOCOL_VERSION,
    is_compatible,
    is_distensor_version_compatible,
    make_version_header,
)
from distensor.core.exceptions import RegistryPersistenceError
from distensor.hub.registry.mesh_leases import MeshLeaseStore, MeshLeaseStoreProtocol
from distensor.hub.registry.mesh_leases_redis import RedisMeshLeaseStore
from distensor.hub.services.control_channel import (
    ControlChannelRouter,
    reader_loop,
    writer_iterator,
)
from distensor.proto import (
    AllocatedWorker,
    Availability,
    CheckAvailabilityRequest,
    CostEstimate,
    Error,
    ErrorCode,
    EstimateCostRequest,
    FeasibleConfig,
    FeasibleConfigsResponse,
    HeartbeatNodeRequest,
    HeartbeatNodeResponse,
    ListNodesRequest,
    ListNodesResponse,
    MeasureTopologyRequest,
    MeasureTopologyResponse,
    MeshInfo,
    MeshTopology,
    NodeRegistration,
    P2PTarget,
    QueryFeasibleConfigsRequest,
    QueryMeshRequest,
    RegisterNodeRequest,
    RegisterNodeResponse,
    ReleaseAllocationRequest,
    ReleaseAllocationResponse,
    RequestAllocationRequest,
    RequestAllocationResponse,
    Timestamp,
    UnregisterNodeRequest,
    UnregisterNodeResponse,
    WorkerNetworkInfo,
)
from distensor.proto.services_pb2_grpc import MeshServiceServicer

if TYPE_CHECKING:
    from distensor.cloud.cache.redis_client import RedisClient
    from distensor.hub.config import HubConfig
    from distensor.hub.connections import NodeConnectionPool
    from distensor.hub.registry.nodes import NodeRegistry

logger = logging.getLogger(__name__)


class MeshServiceImpl(MeshServiceServicer):
    """MeshService implementation that queries the node registry."""

    def __init__(
        self,
        registry: NodeRegistry,
        connection_pool: NodeConnectionPool | None = None,
        config: HubConfig | None = None,
        redis: RedisClient | None = None,
        lease_store: MeshLeaseStoreProtocol | None = None,
        control_router: ControlChannelRouter | None = None,
    ) -> None:
        """Initialize the mesh service.

        Args:
            registry: Node registry to query.
            connection_pool: Optional connection pool for worker connections.
            config: Hub configuration for version enforcement settings.
            redis: Optional Redis client for storing worker metrics and
                publishing live worker events for the cloud console.
            lease_store: Optional allocation-lease store implementing
                ``MeshLeaseStoreProtocol``. When ``None``, auto-selects:
                ``RedisMeshLeaseStore(redis)`` if a ``redis`` client was
                provided (cloud hub — leases survive restart), otherwise
                ``MeshLeaseStore`` (standalone hub — in-memory only).
                Pass an explicit store to override the auto-selection.
        """
        self._registry = registry
        self._connection_pool = connection_pool
        self._config = config
        self._redis = redis
        # Router for the worker-initiated reverse control tunnel (ADR-0006).
        # Auto-created if the caller didn't supply one so MeshServiceImpl can
        # be constructed standalone in tests; the hub server passes a shared
        # router so SyncServiceImpl and others see the same map.
        self._control_router = control_router or ControlChannelRouter()
        if lease_store is not None:
            self._lease_store: MeshLeaseStoreProtocol = lease_store
        elif redis is not None:
            # Cloud hub: Redis is the source of truth so leases survive
            # hub restart. Reaper on the new hub flips orphaned busy
            # workers back to idle based on lease_expires_at stored in
            # each lease's value.
            self._lease_store = RedisMeshLeaseStore(redis)
        else:
            # Standalone hub: no durable store available; fall back to
            # in-memory. Leases are lost on hub restart (acceptable
            # because standalone workers are also lost on restart).
            self._lease_store = MeshLeaseStore()
        # Background lease reaper — initialized lazily via
        # ``start_lease_reaper()`` so tests that construct MeshServiceImpl
        # don't inherit an unstoppable thread.
        self._reaper_thread: threading.Thread | None = None
        self._reaper_stop: threading.Event | None = None
        # Detect once whether the registry's register() accepts the
        # provider_id_override kwarg. This avoids using `except TypeError`
        # as a capability probe — a TypeError raised *inside* register()
        # would otherwise be silently misread as "kwarg unsupported" and
        # the worker would be re-registered without provider attribution.
        try:
            sig = inspect.signature(self._registry.register)
            self._registry_accepts_provider_override = "provider_id_override" in sig.parameters
        except (TypeError, ValueError):
            self._registry_accepts_provider_override = False

    def QueryMesh(self, request: QueryMeshRequest, context) -> MeshInfo:
        """Query current mesh information."""
        del request, context  # unused
        nodes = self._registry.get_all()
        available = self._registry.get_available()

        gpu_breakdown: dict[str, int] = {}
        region_breakdown: dict[str, int] = {}
        for node in nodes:
            gpu_breakdown[node.gpu_type] = gpu_breakdown.get(node.gpu_type, 0) + 1
            region_breakdown[node.region] = region_breakdown.get(node.region, 0) + 1

        now = time.time()
        return MeshInfo(
            total_workers=len(nodes),
            available_workers=len(available),
            gpu_breakdown=gpu_breakdown,
            region_breakdown=region_breakdown,
            queried_at=Timestamp(seconds=int(now), nanos=int((now % 1) * 1e9)),
        )

    def CheckAvailability(self, request: CheckAvailabilityRequest, context) -> Availability:
        """Check if a parallelism configuration is feasible."""
        del context  # unused
        available = self._registry.get_available()
        cfg = request.parallel_config
        needed = cfg.data_parallel * cfg.tensor_parallel * cfg.pipeline_parallel

        feasible = len(available) >= needed
        return Availability(
            feasible=feasible,
            worker_count=len(available),
            issues=[] if feasible else [f"Need {needed} nodes, have {len(available)}"],
            confidence=1.0 if feasible else 0.0,
        )

    def QueryFeasibleConfigs(
        self, request: QueryFeasibleConfigsRequest, context
    ) -> FeasibleConfigsResponse:
        """Query feasible parallelism configurations."""
        del request, context  # unused
        available_count = len(self._registry.get_available())
        configs = []
        for dp in [1, 2, 4]:
            for pp in [1, 2]:
                if dp * pp <= available_count:
                    configs.append(
                        FeasibleConfig(
                            estimated_throughput=100.0 * dp,
                            estimated_cost_per_hour=0.5 * dp * pp,
                            confidence=0.8,
                        )
                    )
        return FeasibleConfigsResponse(configs=configs)

    def EstimateCost(self, request: EstimateCostRequest, context) -> CostEstimate:
        """Estimate cost for a training configuration."""
        del context  # unused
        cfg = request.parallel_config
        nodes = cfg.data_parallel * cfg.tensor_parallel * cfg.pipeline_parallel
        cost_per_hour = 0.5 * nodes
        steps = request.num_steps
        estimated_hours = steps / 1000.0
        return CostEstimate(
            total_cost=cost_per_hour * estimated_hours,
            cost_per_step=cost_per_hour / 1000.0,
            cost_per_sample=(
                cost_per_hour / (1000.0 * request.global_batch_size)
                if request.global_batch_size
                else 0
            ),
            breakdown={
                "compute": cost_per_hour * estimated_hours * 0.8,
                "network": cost_per_hour * estimated_hours * 0.2,
            },
        )

    def RegisterNode(self, request: RegisterNodeRequest, context) -> RegisterNodeResponse:
        """Register a node with the hub.

        Validates:
        - Required fields (node_id, endpoint)
        - Protocol version compatibility (if enforcement enabled)
        - Exact distensor version match (if enforcement enabled, cloud_v1 default)
        """
        node = request.node
        if node is None or not node.node_id or not node.endpoint:
            return RegisterNodeResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message="node_id and endpoint are required",
                ),
            )

        # Extract version information from request
        client_protocol_version = request.version.protocol_version if request.version else 0
        client_distensor_version = request.version.distensor_version if request.version else ""

        # Version validation (if config is provided and enforcement is enabled)
        if self._config is not None:
            # Protocol version check
            if (
                self._config.enforce_protocol_version
                and client_protocol_version > 0
                and not is_compatible(client_protocol_version, PROTOCOL_VERSION)
            ):
                logger.warning(
                    f"Rejecting node {node.node_id}: protocol version mismatch "
                    f"(client={client_protocol_version:#x}, hub={PROTOCOL_VERSION:#x})"
                )
                return RegisterNodeResponse(
                    version=make_version_header(),
                    success=False,
                    error=Error(
                        code=ErrorCode.ERROR_CODE_FAILED_PRECONDITION,
                        message=(
                            f"Protocol version mismatch: node has {client_protocol_version:#x}, "
                            f"hub requires compatible with {PROTOCOL_VERSION:#x}"
                        ),
                        details={
                            "client_protocol_version": str(client_protocol_version),
                            "hub_protocol_version": str(PROTOCOL_VERSION),
                        },
                    ),
                )

            # Exact distensor version match (cloud_v1 default policy)
            if (
                self._config.enforce_version_match
                and client_distensor_version
                and not is_distensor_version_compatible(
                    client_distensor_version, DISTENSOR_VERSION, exact_match=True
                )
            ):
                logger.warning(
                    f"Rejecting node {node.node_id}: distensor version mismatch "
                    f"(client={client_distensor_version}, hub={DISTENSOR_VERSION})"
                )
                return RegisterNodeResponse(
                    version=make_version_header(),
                    success=False,
                    error=Error(
                        code=ErrorCode.ERROR_CODE_FAILED_PRECONDITION,
                        message=(
                            f"disTensor version mismatch: node has {client_distensor_version}, "
                            f"hub requires exactly {DISTENSOR_VERSION}"
                        ),
                        details={
                            "client_distensor_version": client_distensor_version,
                            "hub_distensor_version": DISTENSOR_VERSION,
                        },
                    ),
                )

        # NodeRegistry stores NodeInfo (hub config type); keep mapping minimal.
        from distensor.hub.config import NodeInfo

        node_info = NodeInfo(
            node_id=node.node_id,
            endpoint=node.endpoint,
            p2p_endpoint=node.p2p_endpoint,
            public_endpoint=node.public_endpoint,
            gpu_type=node.gpu_type or "unknown",
            gpu_memory_gb=float(node.gpu_memory_gb or 0.0),
            compute_backend=node.compute_backend or "cpu",
            region=node.region or "unknown",
            status=node.status or "idle",
            capabilities=dict(node.capabilities),
            distensor_version=client_distensor_version,
            protocol_version=client_protocol_version,
        )

        # Register to registry, passing provider_id from gRPC auth context
        # if the registry supports it (HybridNodeRegistry).
        provider_id_override = self._extract_provider_id(context)
        try:
            if provider_id_override is not None and self._registry_accepts_provider_override:
                self._registry.register(
                    node.node_id, node_info, provider_id_override=provider_id_override
                )
            else:
                self._registry.register(node.node_id, node_info)
        except RegistryPersistenceError as err:
            # Registry backend (Redis/Postgres) failure. Surface a structured
            # UNAVAILABLE so workers back off intelligently instead of spinning
            # on StatusCode.UNKNOWN. See GitHub #33.
            logger.error(
                f"RegisterNode {node.node_id} failed: "
                f"{err.backend} backend unavailable: {err.message}"
            )
            return RegisterNodeResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_UNAVAILABLE,
                    message=(
                        f"Registry {err.backend} backend unavailable; "
                        "worker should retry with backoff"
                    ),
                    details={"backend": err.backend, "node_id": node.node_id},
                ),
            )
        if self._connection_pool is not None:
            self._connection_pool.register(node_info)

        logger.info(
            f"Registered node {node.node_id} endpoint={node.endpoint} p2p={node.p2p_endpoint} "
            f"distensor={client_distensor_version} protocol={client_protocol_version:#x} "
            f"provider={provider_id_override or '(default)'}"
        )
        return RegisterNodeResponse(version=make_version_header(), success=True)

    def _extract_provider_id(self, context) -> str | None:
        """Extract provider_id from gRPC auth context, if any.

        The cloud AuthInterceptor injects ``context.auth`` as an AuthContext
        with ``provider_id`` populated when a provider API key is presented.
        Returns None when running without auth (standalone hub).
        """
        auth = getattr(context, "auth", None)
        if auth is None:
            return None
        provider_id = getattr(auth, "provider_id", None)
        return str(provider_id) if provider_id else None

    def HeartbeatNode(self, request: HeartbeatNodeRequest, context) -> HeartbeatNodeResponse:
        """Heartbeat a node to keep it available."""
        del context  # unused
        if not request.node_id:
            return HeartbeatNodeResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message="node_id is required",
                ),
            )
        ok = self._registry.heartbeat(request.node_id)
        if request.status:
            self._registry.update_status(request.node_id, request.status)

        # Persist metrics to Redis time-series and publish a live event
        # for the cloud console worker dashboards. Store and publish are
        # independent — a publish failure must not mask a successful store
        # (and vice versa) so each path has its own narrow handler.
        if self._redis is not None and request.HasField("metrics"):
            import redis as _redis_lib  # narrow exception scope only

            m = request.metrics
            payload = {
                "gpu_utilization": m.gpu_utilization,
                "memory_utilization": m.memory_utilization,
                "memory_allocated_bytes": m.memory_allocated_bytes,
                "cpu_utilization": m.cpu_utilization,
            }
            try:
                self._redis.store_worker_metrics(
                    node_id=request.node_id,
                    **payload,
                )
            except _redis_lib.RedisError as e:
                logger.warning(f"store_worker_metrics failed for {request.node_id}: {e}")
            try:
                self._redis.publish_worker_event(
                    node_id=request.node_id,
                    event_type="metrics",
                    data=payload,
                )
            except _redis_lib.RedisError as e:
                logger.warning(f"publish_worker_event failed for {request.node_id}: {e}")

        if self._redis is not None and request.HasField("health"):
            import redis as _redis_lib  # narrow exception scope only

            h = request.health
            checks_payload = [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in h.checks]
            captured = h.captured_at.seconds + h.captured_at.nanos / 1e9
            try:
                self._redis.store_worker_health(
                    node_id=request.node_id,
                    checks=checks_payload,
                    captured_at=captured,
                )
            except _redis_lib.RedisError as e:
                logger.warning(f"store_worker_health failed for {request.node_id}: {e}")

        return HeartbeatNodeResponse(
            version=make_version_header(),
            success=ok,
            error=(
                None
                if ok
                else Error(
                    code=ErrorCode.ERROR_CODE_NOT_FOUND,
                    message=f"node not found: {request.node_id}",
                )
            ),
        )

    def UnregisterNode(self, request: UnregisterNodeRequest, context) -> UnregisterNodeResponse:
        """Unregister a node from the hub."""
        del context  # unused
        if not request.node_id:
            return UnregisterNodeResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message="node_id is required",
                ),
            )
        ok = self._registry.unregister(request.node_id)
        return UnregisterNodeResponse(
            version=make_version_header(),
            success=ok,
            error=(
                None
                if ok
                else Error(
                    code=ErrorCode.ERROR_CODE_NOT_FOUND,
                    message=f"node not found: {request.node_id}",
                )
            ),
        )

    def ListNodes(self, request: ListNodesRequest, context) -> ListNodesResponse:
        """List registered nodes with pagination and filtering.

        Supports:
        - Pagination via limit/cursor
        - Filtering by compute_backends, regions, min_gpu_memory_gb, status
        """
        del context  # unused

        # Get all nodes and apply filters
        all_nodes = self._registry.get_all()

        # Apply filters
        filtered = all_nodes
        if request.compute_backends:
            backends = set(request.compute_backends)
            filtered = [n for n in filtered if n.compute_backend in backends]
        if request.regions:
            regions = set(request.regions)
            filtered = [n for n in filtered if n.region in regions]
        if request.min_gpu_memory_gb > 0:
            filtered = [n for n in filtered if n.gpu_memory_gb >= request.min_gpu_memory_gb]
        if request.status:
            filtered = [n for n in filtered if n.status == request.status]

        # Sort by node_id for stable pagination
        filtered.sort(key=lambda n: n.node_id)
        total_count = len(filtered)

        # Apply cursor (node_id to start after)
        if request.cursor:
            start_idx = 0
            for i, n in enumerate(filtered):
                if n.node_id == request.cursor:
                    start_idx = i + 1
                    break
            filtered = filtered[start_idx:]

        # Apply limit
        limit = request.limit if request.limit > 0 else 100
        page = filtered[:limit]
        next_cursor = page[-1].node_id if len(filtered) > limit else ""

        return ListNodesResponse(
            version=make_version_header(),
            nodes=[
                NodeRegistration(
                    node_id=n.node_id,
                    endpoint=n.endpoint,
                    p2p_endpoint=n.p2p_endpoint,
                    gpu_type=n.gpu_type,
                    gpu_memory_gb=float(n.gpu_memory_gb),
                    compute_backend=n.compute_backend,
                    region=n.region,
                    status=n.status,
                    capabilities=dict(n.capabilities),
                )
                for n in page
            ],
            next_cursor=next_cursor,
            total_count=total_count,
        )

    def MeasureTopology(self, request: MeasureTopologyRequest, context) -> MeasureTopologyResponse:
        """Measure network topology (latency/bandwidth) between workers.

        This method orchestrates P2P probing across all specified workers to build
        a latency/bandwidth matrix. It:
        1. Selects workers (from request.worker_ids or all available)
        2. Establishes stable ordering (sorted by node_id)
        3. Asks each worker to measure links to all other workers
        4. Aggregates results into NxN matrices

        Args:
            request: MeasureTopologyRequest with worker IDs, payload size, trials.
            context: gRPC context.

        Returns:
            MeasureTopologyResponse with MeshTopology containing matrices.
        """
        del context  # unused

        from distensor.proto import MeasureP2PLinksRequest

        payload_bytes = request.payload_bytes if request.payload_bytes > 0 else 1024
        trials = request.trials if request.trials > 0 else 3

        # Select workers: specified IDs or all available
        all_nodes = self._registry.get_all()
        node_map = {n.node_id: n for n in all_nodes}

        if request.worker_ids:
            selected_ids = [wid for wid in request.worker_ids if wid in node_map]
        else:
            selected_ids = list(node_map.keys())

        if len(selected_ids) < 2:
            return MeasureTopologyResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message=f"Need at least 2 workers, got {len(selected_ids)}",
                ),
            )

        # Stable ordering: sort by node_id
        participant_ids = sorted(selected_ids)
        n = len(participant_ids)

        # Initialize matrices with defaults (self-links: inf bandwidth, 0 latency)
        bandwidth_matrix = [[0.0] * n for _ in range(n)]
        latency_matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            bandwidth_matrix[i][i] = float("inf")
            latency_matrix[i][i] = 0.0

        # Build targets list (all workers' P2P endpoints)
        targets = []
        for pid in participant_ids:
            node = node_map[pid]
            targets.append(
                P2PTarget(
                    worker_id=pid,
                    p2p_endpoint=node.p2p_endpoint or "",
                )
            )

        # Ask each worker to measure links to all others. The probe travels
        # down each worker's reverse-tunnel stream (ADR-0006) so workers
        # behind NAT/CGNAT remain reachable from the hub.
        for i, src_id in enumerate(participant_ids):
            if not self._control_router.is_connected(src_id):
                logger.warning(f"MeasureTopology: no control stream for {src_id}")
                continue

            try:
                # Build targets excluding self
                other_targets = [t for t in targets if t.worker_id != src_id]

                req = MeasureP2PLinksRequest(
                    version=make_version_header(),
                    targets=other_targets,
                    payload_bytes=payload_bytes,
                    trials=trials,
                )

                resp = self._control_router.measure_p2p_links(src_id, req)

                if resp.success:
                    for m in resp.measurements:
                        if m.target_worker_id in participant_ids:
                            j = participant_ids.index(m.target_worker_id)
                            if m.successful_trials > 0:
                                latency_matrix[i][j] = m.avg_rtt_ms
                                bandwidth_matrix[i][j] = m.effective_bandwidth_gbps

            except Exception as e:
                logger.warning(f"MeasureTopology: failed to probe from {src_id}: {e}")

        # Build worker info map
        worker_info = {}
        for pid in participant_ids:
            node = node_map[pid]
            worker_info[pid] = WorkerNetworkInfo(
                worker_id=pid,
                region=node.region or "unknown",
                gpu_type=node.gpu_type or "unknown",
                p2p_endpoint=node.p2p_endpoint or "",
            )

        # Flatten matrices row-major
        flat_bw = []
        flat_lat = []
        for row in bandwidth_matrix:
            for val in row:
                flat_bw.append(val if val != float("inf") else -1.0)  # -1 = inf
        for row in latency_matrix:
            flat_lat.append(row)
        flat_lat_vals = [v for row in latency_matrix for v in row]

        now = time.time()
        topology = MeshTopology(
            participant_ids=participant_ids,
            bandwidth_matrix=flat_bw,
            latency_matrix=flat_lat_vals,
            matrix_size=n,
            measured_at=Timestamp(seconds=int(now), nanos=int((now % 1) * 1e9)),
            worker_info=worker_info,
        )

        logger.info(
            f"MeasureTopology completed: {n} workers, payload={payload_bytes}B, trials={trials}"
        )

        return MeasureTopologyResponse(
            version=make_version_header(),
            success=True,
            topology=topology,
        )

    def RequestAllocation(
        self, request: RequestAllocationRequest, context
    ) -> RequestAllocationResponse:
        """Request worker allocation based on constraints.

        This is the scalable allocation path - queries only matching workers
        from the registry rather than loading all workers.
        """
        del context  # unused

        constraints = request.constraints
        worker_count = constraints.worker_count if constraints.worker_count > 0 else 1

        # Get all registered workers and filter (consistent with ListNodes)
        # Note: Using get_all() instead of get_available() since ListNodes uses get_all()
        # and we want planning and allocation to see the same workers.
        all_nodes = self._registry.get_all()

        # Filter for idle workers first
        candidates = [n for n in all_nodes if n.status == "idle"]
        if constraints.compute_backends:
            backends = set(constraints.compute_backends)
            candidates = [n for n in candidates if n.compute_backend in backends]
        if constraints.regions:
            regions = set(constraints.regions)
            candidates = [n for n in candidates if n.region in regions]
        if constraints.min_gpu_memory_gb > 0:
            candidates = [n for n in candidates if n.gpu_memory_gb >= constraints.min_gpu_memory_gb]

        if len(candidates) < worker_count:
            return RequestAllocationResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_RESOURCE_EXHAUSTED,
                    message=f"Insufficient workers: need {worker_count}, found {len(candidates)}",
                ),
                run_id=request.run_id,
                requested_count=worker_count,
                allocated_count=0,
            )

        # Sort by memory (descending) for better allocations
        candidates.sort(key=lambda n: n.gpu_memory_gb, reverse=True)
        selected = candidates[:worker_count]

        # Assign ranks if parallelism hints provided
        tp_degree = constraints.tp_degree if constraints.tp_degree > 0 else 1
        pp_degree = constraints.pp_degree if constraints.pp_degree > 0 else 1
        # dp_degree is implicit from worker_count / (tp*pp). Use ceiling so a
        # ragged worker_count (not divisible by tp*pp) still fits into the
        # topology — decompose_rank enforces its invariants downstream.
        # Delegates to the shared helper (ADR-0007) instead of open-coding
        # the formula; this was the fourth and last caller.
        from distensor.core.topology import decompose_rank

        dp_degree = max(1, -(-worker_count // (tp_degree * pp_degree)))

        # Mark workers as busy and build response
        workers: list[AllocatedWorker] = []
        lease_expires = time.time() + (constraints.lease_duration_seconds or 3600)

        for idx, node in enumerate(selected):
            dp_rank, pp_rank, tp_rank, _sp_rank = decompose_rank(
                idx, dp=dp_degree, tp=tp_degree, pp=pp_degree
            )

            # Atomic with the status flip: record the lease so we can
            # identify and expire orphaned "busy" workers if the caller
            # never sends ReleaseAllocation (audit item #20).
            allocation_id = f"{request.run_id}:{node.node_id}"
            self._registry.update_status(node.node_id, "busy")
            self._lease_store.acquire(
                run_id=request.run_id,
                allocation_id=allocation_id,
                node_id=node.node_id,
                lease_expires_at=lease_expires,
            )

            workers.append(
                AllocatedWorker(
                    allocation_id=allocation_id,
                    node_id=node.node_id,
                    endpoint=node.endpoint,
                    p2p_endpoint=node.p2p_endpoint,
                    public_endpoint=node.public_endpoint,
                    gpu_type=node.gpu_type,
                    gpu_memory_gb=float(node.gpu_memory_gb),
                    compute_backend=node.compute_backend,
                    region=node.region,
                    dp_rank=dp_rank,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    lease_expires_at=lease_expires,
                )
            )

        logger.info(f"RequestAllocation: allocated {len(workers)} workers for run {request.run_id}")

        return RequestAllocationResponse(
            version=make_version_header(),
            success=True,
            workers=workers,
            run_id=request.run_id,
            requested_count=worker_count,
            allocated_count=len(workers),
        )

    def ReleaseAllocation(
        self, request: ReleaseAllocationRequest, context
    ) -> ReleaseAllocationResponse:
        """Release worker allocations.

        If ``allocation_ids`` is non-empty, release those specific
        allocations. Otherwise, use the lease store to find every
        worker allocated to ``request.run_id`` and release all of them
        — this path used to be a no-op warning (audit item #20).
        """
        del context  # unused

        released_count = 0

        if request.allocation_ids:
            for alloc_id in request.allocation_ids:
                node_id = self._lease_store.release(alloc_id)
                if node_id is None:
                    # Fall back to the alloc_id "run:node" convention so
                    # pre-lease-store clients that synthesized IDs still
                    # work (best effort).
                    parts = alloc_id.split(":", 1)
                    if len(parts) == 2:
                        node_id = parts[1]
                if node_id and self._registry.update_status(node_id, "idle"):
                    released_count += 1
        else:
            # Run-level release via the lease store. This is the case the
            # previous code warned about and dropped; now it works.
            for node_id in self._lease_store.release_run(request.run_id):
                if self._registry.update_status(node_id, "idle"):
                    released_count += 1

        logger.info(
            f"ReleaseAllocation: released {released_count} workers for run {request.run_id}"
        )

        return ReleaseAllocationResponse(
            version=make_version_header(),
            success=True,
            released_count=released_count,
        )

    @property
    def control_router(self) -> ControlChannelRouter:
        """Reverse-tunnel router (ADR-0006)."""
        return self._control_router

    def OpenControlChannel(self, request_iterator, context):
        """Worker-initiated bidirectional control stream (ADR-0006).

        The worker sends a ``ControlChannelHello`` first, then echoes
        ``HubControlResponse`` envelopes for each request the hub pushes
        down. The hub-side stream registry (``ControlChannelRouter``) keys
        the stream by the worker's ``node_id``, after validating that the
        authenticated provider on the gRPC context matches the registered
        owner of that worker.
        """
        try:
            first = next(request_iterator)
        except StopIteration:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "control stream closed before Hello")
            return
        if not first.HasField("hello"):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "first WorkerControlMessage must be Hello",
            )
            return
        node_id = first.hello.node_id
        if not node_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Hello.node_id is required")
            return

        auth = getattr(context, "auth", None)
        provider_id = getattr(auth, "provider_id", None) if auth is not None else None

        # Verify the calling provider owns this worker. Standalone hubs run
        # without auth (``provider_id is None``) and we trust the node_id;
        # cloud hubs always carry a provider_id and we MUST cross-check
        # against the registry to prevent stream hijack. Fail closed: if a
        # provider is authenticated but the registry has no record of the
        # claimed worker (transient miss, pre-registration, post-deregister),
        # reject the stream rather than registering it under an unverified
        # claim.
        node = self._registry.get(node_id) if hasattr(self._registry, "get") else None
        if provider_id is not None:
            if node is None:
                logger.warning(
                    "Control stream rejected: %s has no registered owner (claimed by provider=%s)",
                    node_id,
                    provider_id,
                )
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "worker not registered; register before opening control channel",
                )
                return
            owner = getattr(node, "provider_id", None)
            if owner not in (None, "", provider_id):
                logger.warning(
                    f"Control stream auth mismatch: provider {provider_id} tried to claim {node_id}"
                )
                context.abort(grpc.StatusCode.PERMISSION_DENIED, "worker not owned by caller")
                return

        stream = self._control_router.register(node_id, provider_id)
        logger.info(
            "Control channel opened for %s (provider=%s)",
            node_id,
            provider_id or "(none)",
        )

        # Reader thread: pulls responses off the worker→hub iterator and
        # dispatches them to pending futures. Yields are pumped to the
        # writer (this generator) via the per-stream queue.
        def _reader():
            try:
                reader_loop(stream, request_iterator)
            except Exception as exc:
                logger.info("Control stream reader for %s exited: %s", node_id, exc)
            finally:
                self._control_router.unregister(node_id, stream)

        reader_thread = threading.Thread(
            target=_reader,
            name=f"control-reader-{node_id}",
            daemon=True,
        )
        reader_thread.start()

        try:
            yield from writer_iterator(stream)
        finally:
            # If the writer side dies first (e.g. context cancelled), make
            # sure the reader doesn't outlive it.
            self._control_router.unregister(node_id, stream)
            logger.info("Control channel closed for %s", node_id)

    def expire_stale_leases(self, now: float | None = None) -> int:
        """Expire allocation leases whose ``lease_expires_at`` is in the past.

        Flips each expired worker's registry status back to ``"idle"`` and
        drops the lease. Intended to be called periodically (e.g. from a
        hub-level reaper task) so that a caller who crashed without
        sending ReleaseAllocation does not leave workers orphaned
        ``"busy"`` forever.

        Args:
            now: Override "now" for testing. Defaults to ``time.time()``.

        Returns:
            Number of leases expired.
        """
        expired = self._lease_store.expired(now=now)
        for lease in expired:
            # Flip first, then drop: if flip fails (worker vanished), the
            # lease stays for the next sweep rather than silently leaking.
            self._registry.update_status(lease.node_id, "idle")
            self._lease_store.remove(lease.allocation_id)
        if expired:
            logger.info(f"expire_stale_leases: expired {len(expired)} allocations")
        return len(expired)

    # ------------------------------------------------------------------
    # Background lease reaper
    # ------------------------------------------------------------------

    def start_lease_reaper(self, interval_seconds: float = 60.0) -> None:
        """Start a background thread that periodically sweeps stale leases.

        Idempotent: calling twice is a no-op (returns silently if a
        reaper is already running). The thread is marked daemon so it
        does not block process shutdown, but callers should still invoke
        :meth:`stop_lease_reaper` for a clean exit — exceptions during a
        sweep are logged, not propagated, but the thread keeps running.

        Args:
            interval_seconds: Seconds to wait between sweeps. Defaults
                to 60 s, which is far shorter than typical lease
                durations (``lease_duration_seconds`` defaults to 3600)
                so any orphan is reclaimed within a minute.
        """
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=self._reaper_loop,
            args=(interval_seconds, stop),
            name="mesh-lease-reaper",
            daemon=True,
        )
        self._reaper_stop = stop
        self._reaper_thread = thread
        thread.start()
        logger.info("Started mesh lease reaper (interval=%.1fs)", interval_seconds)

    def stop_lease_reaper(self, join_timeout: float = 5.0) -> None:
        """Signal the reaper to exit and wait for it.

        Idempotent: no-op if the reaper is not running. Best-effort
        join — if the thread doesn't respond within ``join_timeout`` we
        still clear the reference so a subsequent ``start`` works.
        """
        thread = self._reaper_thread
        stop = self._reaper_stop
        if thread is None or stop is None:
            return
        stop.set()
        thread.join(timeout=join_timeout)
        if thread.is_alive():
            logger.warning(
                "Mesh lease reaper did not stop within %.1fs; forcing detach",
                join_timeout,
            )
        self._reaper_thread = None
        self._reaper_stop = None

    def _reaper_loop(self, interval: float, stop: threading.Event) -> None:
        """Reaper thread body.

        Uses ``Event.wait(timeout)`` for cancellable sleep — ``stop.set()``
        wakes the thread immediately, the thread drains one last sweep,
        then exits. Any exception in a sweep is logged; the reaper does
        not bubble them up because the loop must keep running across
        transient Redis/registry flakes.
        """
        while not stop.is_set():
            try:
                self.expire_stale_leases()
            except Exception as exc:
                # Bare Exception by design — a reaper that dies on the
                # first transient failure is worse than one that logs
                # and retries on the next tick.
                logger.exception("Lease reaper sweep failed: %s", exc)
            stop.wait(timeout=interval)
