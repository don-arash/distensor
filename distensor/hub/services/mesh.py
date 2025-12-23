"""MeshService implementation for hub."""

import logging
import time

from distensor.hub.registry.nodes import NodeRegistry
from distensor.proto import (
    Availability,
    CheckAvailabilityRequest,
    CostEstimate,
    EstimateCostRequest,
    FeasibleConfig,
    FeasibleConfigsResponse,
    MeshInfo,
    QueryFeasibleConfigsRequest,
    QueryMeshRequest,
    Timestamp,
)
from distensor.proto.services_pb2_grpc import MeshServiceServicer

logger = logging.getLogger(__name__)


class MeshServiceImpl(MeshServiceServicer):
    """MeshService implementation that queries the node registry."""

    def __init__(self, registry: NodeRegistry) -> None:
        """Initialize the mesh service.

        Args:
            registry: Node registry to query.
        """
        self._registry = registry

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
