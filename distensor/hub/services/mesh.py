"""MeshService implementation for hub.

Includes node registration APIs used by the sandbox docker mesh emulator.
"""

import logging
import time

from distensor.comm.messages import make_version_header
from distensor.hub.connections import NodeConnectionPool
from distensor.hub.registry.nodes import NodeRegistry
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
    MeshInfo,
    NodeRegistration,
    QueryFeasibleConfigsRequest,
    QueryMeshRequest,
    RegisterNodeRequest,
    RegisterNodeResponse,
    Timestamp,
    UnregisterNodeRequest,
    UnregisterNodeResponse,
)
from distensor.proto.services_pb2_grpc import MeshServiceServicer

logger = logging.getLogger(__name__)


class MeshServiceImpl(MeshServiceServicer):
    """MeshService implementation that queries the node registry."""

    def __init__(
        self,
        registry: NodeRegistry,
        connection_pool: NodeConnectionPool | None = None,
    ) -> None:
        """Initialize the mesh service.

        Args:
            registry: Node registry to query.
            connection_pool: Optional connection pool for worker connections.
        """
        self._registry = registry
        self._connection_pool = connection_pool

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
        """Register a node with the hub."""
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
        )

        # Register to both registry and connection pool
        self._registry.register(node.node_id, node_info)
        if self._connection_pool is not None:
            self._connection_pool.register(node_info)

        logger.info(
            f"Registered node {node.node_id} endpoint={node.endpoint} p2p={node.p2p_endpoint}"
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
