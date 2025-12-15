"""MeshService implementation for sandbox coordinator."""

import threading
import time
from dataclasses import dataclass, field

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


@dataclass
class WorkerInfo:
    worker_id: str
    gpu_type: str = "A100"
    gpu_memory_gb: float = 40.0
    region: str = "us-east"
    status: str = "idle"
    last_heartbeat: float = field(default_factory=time.time)


class WorkerRegistry:
    def __init__(self) -> None:
        self._workers: dict[str, WorkerInfo] = {}
        self._lock = threading.Lock()

    def register(self, worker_id: str, info: WorkerInfo) -> None:
        with self._lock:
            self._workers[worker_id] = info

    def unregister(self, worker_id: str) -> None:
        with self._lock:
            self._workers.pop(worker_id, None)

    def heartbeat(self, worker_id: str) -> None:
        with self._lock:
            if worker_id in self._workers:
                self._workers[worker_id].last_heartbeat = time.time()

    def get_all(self) -> list[WorkerInfo]:
        with self._lock:
            return list(self._workers.values())

    def count(self) -> int:
        with self._lock:
            return len(self._workers)

    def get_available(self, stale_threshold: float = 30.0) -> list[WorkerInfo]:
        now = time.time()
        with self._lock:
            return [
                w
                for w in self._workers.values()
                if (now - w.last_heartbeat) < stale_threshold and w.status == "idle"
            ]


class MeshServiceImpl(MeshServiceServicer):
    def __init__(self, registry: WorkerRegistry) -> None:
        self._registry = registry

    def QueryMesh(self, request: QueryMeshRequest, context) -> MeshInfo:  # noqa: ARG002
        del request  # unused
        workers = self._registry.get_all()
        available = self._registry.get_available()

        gpu_breakdown: dict[str, int] = {}
        region_breakdown: dict[str, int] = {}
        for w in workers:
            gpu_breakdown[w.gpu_type] = gpu_breakdown.get(w.gpu_type, 0) + 1
            region_breakdown[w.region] = region_breakdown.get(w.region, 0) + 1

        now = time.time()
        return MeshInfo(
            total_workers=len(workers),
            available_workers=len(available),
            gpu_breakdown=gpu_breakdown,
            region_breakdown=region_breakdown,
            queried_at=Timestamp(seconds=int(now), nanos=int((now % 1) * 1e9)),
        )

    def CheckAvailability(self, request: CheckAvailabilityRequest, context) -> Availability:
        del context  # unused
        available = self._registry.get_available()
        cfg = request.parallel_config
        needed = cfg.data_parallel * cfg.tensor_parallel * cfg.pipeline_parallel

        feasible = len(available) >= needed
        return Availability(
            feasible=feasible,
            worker_count=len(available),
            issues=[] if feasible else [f"Need {needed} workers, have {len(available)}"],
            confidence=1.0 if feasible else 0.0,
        )

    def QueryFeasibleConfigs(
        self, request: QueryFeasibleConfigsRequest, context
    ) -> FeasibleConfigsResponse:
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
        del context  # unused
        cfg = request.parallel_config
        workers = cfg.data_parallel * cfg.tensor_parallel * cfg.pipeline_parallel
        cost_per_hour = 0.5 * workers
        steps = request.num_steps
        estimated_hours = steps / 1000.0
        return CostEstimate(
            total_cost=cost_per_hour * estimated_hours,
            cost_per_step=cost_per_hour / 1000.0,
            cost_per_sample=cost_per_hour / (1000.0 * request.global_batch_size)
            if request.global_batch_size
            else 0,
            breakdown={
                "compute": cost_per_hour * estimated_hours * 0.8,
                "network": cost_per_hour * estimated_hours * 0.2,
            },
        )
