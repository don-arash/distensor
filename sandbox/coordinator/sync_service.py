"""SyncService implementation for coordinator.

Manages worker topology assignments for 4D parallel sync operations.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from distensor.proto import (
    AssignTopologyRequest,
    AssignTopologyResponse,
    Error,
    ErrorCode,
    GetSyncEventsRequest,
    GetSyncEventsResponse,
    GetTopologyRequest,
    ParallelismConfig,
    SyncEvent,
    SyncWorkerPosition,
    TopologyResponse,
    VersionHeader,
)
from distensor.proto.services_pb2_grpc import SyncServiceServicer

if TYPE_CHECKING:
    import grpc

logger = logging.getLogger(__name__)


def make_version_header() -> VersionHeader:
    """Create a version header."""
    return VersionHeader(protocol_version=65536)  # 1.0


@dataclass
class TopologyAssignment:
    """Stores a topology assignment for a job."""

    job_id: str
    parallelism: ParallelismConfig
    workers: list[SyncWorkerPosition]
    created_at: float = field(default_factory=time.time)


@dataclass
class SyncEventRecord:
    """Stores a sync event."""

    event: SyncEvent
    job_id: str
    timestamp: float = field(default_factory=time.time)


class TopologyRegistry:
    """Registry for worker topology assignments."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._topologies: dict[str, TopologyAssignment] = {}
        self._events: list[SyncEventRecord] = []
        self._max_events = 10000

    def assign_topology(
        self,
        job_id: str,
        parallelism: ParallelismConfig,
        worker_ids: list[str],
        base_port: int = 50053,
    ) -> list[SyncWorkerPosition]:
        """Assign workers to a 4D topology grid.

        Workers are assigned in order:
        - Innermost: TP rank (fastest varying)
        - Middle: PP stage
        - Outermost: DP rank (slowest varying)

        Total workers = dp x tp x pp
        """
        dp = parallelism.data_parallel or 1
        tp = parallelism.tensor_parallel or 1
        pp = parallelism.pipeline_parallel or 1
        total_required = dp * tp * pp

        if len(worker_ids) < total_required:
            raise ValueError(
                f"Need {total_required} workers for {dp}x{tp}x{pp} topology, "
                f"got {len(worker_ids)}"
            )

        positions: list[SyncWorkerPosition] = []
        idx = 0

        for dp_rank in range(dp):
            for pp_stage in range(pp):
                for tp_rank in range(tp):
                    worker_id = worker_ids[idx]
                    pos = SyncWorkerPosition(
                        worker_id=worker_id,
                        address=f"{worker_id}:{base_port}",
                        dp_rank=dp_rank,
                        tp_rank=tp_rank,
                        pp_stage=pp_stage,
                        p2p_port=base_port,
                    )
                    positions.append(pos)
                    idx += 1

        with self._lock:
            self._topologies[job_id] = TopologyAssignment(
                job_id=job_id,
                parallelism=parallelism,
                workers=positions,
            )

        logger.info(f"Assigned topology for job {job_id}: {dp}x{tp}x{pp}")
        return positions

    def get_topology(self, job_id: str) -> TopologyAssignment | None:
        """Get topology for a job."""
        with self._lock:
            return self._topologies.get(job_id)

    def record_event(self, job_id: str, event: SyncEvent) -> None:
        """Record a sync event."""
        with self._lock:
            self._events.append(SyncEventRecord(event=event, job_id=job_id))
            # Trim old events
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events :]

    def get_events(
        self, job_id: str, limit: int = 100, since_timestamp: float = 0.0
    ) -> list[SyncEvent]:
        """Get sync events for a job."""
        with self._lock:
            matching = [
                r.event
                for r in self._events
                if r.job_id == job_id and r.timestamp > since_timestamp
            ]
            return matching[-limit:]


class SyncServiceImpl(SyncServiceServicer):
    """gRPC service for sync topology management."""

    def __init__(self, registry: TopologyRegistry | None = None) -> None:
        self._registry = registry or TopologyRegistry()

    @property
    def registry(self) -> TopologyRegistry:
        """Get the topology registry."""
        return self._registry

    def GetTopology(
        self, request: GetTopologyRequest, context: grpc.ServicerContext
    ) -> TopologyResponse:
        """Get the worker topology for a job."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else ""
        if not job_id:
            return TopologyResponse(
                version=make_version_header(),
                workers=[],
            )

        assignment = self._registry.get_topology(job_id)
        if not assignment:
            return TopologyResponse(
                version=make_version_header(),
                workers=[],
            )

        return TopologyResponse(
            version=make_version_header(),
            workers=assignment.workers,
            parallelism=assignment.parallelism,
        )

    def AssignTopology(
        self, request: AssignTopologyRequest, context: grpc.ServicerContext
    ) -> AssignTopologyResponse:
        """Assign workers to a 4D topology."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else str(uuid.uuid4())
        parallelism = request.parallelism or ParallelismConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=1
        )
        worker_ids = list(request.worker_ids)

        try:
            positions = self._registry.assign_topology(
                job_id=job_id,
                parallelism=parallelism,
                worker_ids=worker_ids,
            )
            return AssignTopologyResponse(
                version=make_version_header(),
                success=True,
                assignments=positions,
            )
        except ValueError as e:
            return AssignTopologyResponse(
                version=make_version_header(),
                success=False,
                error=Error(
                    code=ErrorCode.ERROR_CODE_INVALID_ARGUMENT,
                    message=str(e),
                ),
            )

    def GetSyncEvents(
        self, request: GetSyncEventsRequest, context: grpc.ServicerContext
    ) -> GetSyncEventsResponse:
        """Get sync events for observability."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else ""
        limit = request.limit or 100
        since_ts = 0.0
        if request.since:
            since_ts = request.since.seconds + request.since.nanos / 1e9

        events = self._registry.get_events(job_id, limit, since_ts)
        return GetSyncEventsResponse(
            version=make_version_header(),
            events=events,
        )

