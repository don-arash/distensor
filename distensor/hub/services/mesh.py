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

import logging
import time
from typing import TYPE_CHECKING

from distensor.comm.messages import (
    DISTENSOR_VERSION,
    PROTOCOL_VERSION,
    is_compatible,
    is_distensor_version_compatible,
    make_version_header,
)
from distensor.proto import (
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
    Timestamp,
    UnregisterNodeRequest,
    UnregisterNodeResponse,
    WorkerNetworkInfo,
)
from distensor.proto.services_pb2_grpc import MeshServiceServicer

if TYPE_CHECKING:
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
    ) -> None:
        """Initialize the mesh service.

        Args:
            registry: Node registry to query.
            connection_pool: Optional connection pool for worker connections.
            config: Hub configuration for version enforcement settings.
        """
        self._registry = registry
        self._connection_pool = connection_pool
        self._config = config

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
        del context  # unused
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
            gpu_type=node.gpu_type or "unknown",
            gpu_memory_gb=float(node.gpu_memory_gb or 0.0),
            compute_backend=node.compute_backend or "cpu",
            region=node.region or "unknown",
            status=node.status or "idle",
            capabilities=dict(node.capabilities),
            distensor_version=client_distensor_version,
            protocol_version=client_protocol_version,
        )

        # Register to both registry and connection pool
        self._registry.register(node.node_id, node_info)
        if self._connection_pool is not None:
            self._connection_pool.register(node_info)

        logger.info(
            f"Registered node {node.node_id} endpoint={node.endpoint} p2p={node.p2p_endpoint} "
            f"distensor={client_distensor_version} protocol={client_protocol_version:#x}"
        )
        return RegisterNodeResponse(version=make_version_header(), success=True)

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
        """List registered nodes and their endpoints."""
        del request, context  # unused
        nodes = self._registry.get_all()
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
                for n in nodes
            ],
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

        from distensor.comm.grpc_client import ClientConfig, ClientManager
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

        # Ask each worker to measure links to all others
        for i, src_id in enumerate(participant_ids):
            src_node = node_map[src_id]
            if not src_node.endpoint:
                logger.warning(f"MeasureTopology: no endpoint for {src_id}")
                continue

            try:
                manager = ClientManager(
                    ClientConfig(
                        endpoint=src_node.endpoint,
                        timeout_seconds=30.0,
                        max_retries=1,
                        insecure=True,
                    )
                )

                # Build targets excluding self
                other_targets = [t for t in targets if t.worker_id != src_id]

                req = MeasureP2PLinksRequest(
                    version=make_version_header(),
                    targets=other_targets,
                    payload_bytes=payload_bytes,
                    trials=trials,
                )

                resp = manager.compute.MeasureP2PLinks(req)
                manager.close()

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
