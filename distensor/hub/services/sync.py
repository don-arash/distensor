"""SyncService implementation for hub.

Manages node topology assignments for 4D parallel sync operations.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from distensor.comm.messages import make_version_header
from distensor.hub.registry.topology import TopologyRegistry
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
)
from distensor.proto.services_pb2_grpc import SyncServiceServicer

if TYPE_CHECKING:
    import grpc

    from distensor.hub.connections import NodeConnectionPool

logger = logging.getLogger(__name__)


def _format_topology(*, job_id: str, assignment: object) -> str:
    """Format a topology assignment for coordinator logs.

    Args:
        job_id: Job identifier.
        assignment: Topology assignment object (TopologyRegistry output).

    Returns:
        Human-readable, multi-line summary.
    """
    positions = getattr(assignment, "positions", [])
    dp_degree = int(getattr(assignment, "dp_degree", 1) or 1)
    tp_degree = int(getattr(assignment, "tp_degree", 1) or 1)
    pp_degree = int(getattr(assignment, "pp_degree", 1) or 1)

    lines: list[str] = []
    lines.append("Assigned topology:")
    lines.append(f"  job_id={job_id} DP={dp_degree} TP={tp_degree} PP={pp_degree}")
    lines.append("  workers:")
    for pos in sorted(positions, key=lambda p: (p.dp_rank, p.pp_stage, p.tp_rank, p.node_id)):
        lines.append(f"    - {pos.node_id}: dp={pos.dp_rank} tp={pos.tp_rank} pp={pos.pp_stage}")
    lines.append("  dp_replicas:")
    for dp_rank in range(dp_degree):
        lines.append(f"    dp_rank={dp_rank}:")
        for pp_stage in range(pp_degree):
            workers = [p for p in positions if p.dp_rank == dp_rank and p.pp_stage == pp_stage]
            workers.sort(key=lambda p: p.tp_rank)
            mapping = ", ".join([f"tp{p.tp_rank}={p.node_id}" for p in workers])
            lines.append(f"      pp_stage={pp_stage}: {mapping}")
    return "\n".join(lines)


class SyncServiceImpl(SyncServiceServicer):
    """gRPC service for sync topology management."""

    def __init__(
        self,
        registry: TopologyRegistry | None = None,
        connection_pool: NodeConnectionPool | None = None,
    ) -> None:
        """Initialize the sync service.

        Args:
            registry: Topology registry (optional, creates one if not provided).
            connection_pool: Connection pool for querying worker nodes.
        """
        self._registry = registry or TopologyRegistry()
        self._connection_pool = connection_pool

    @property
    def registry(self) -> TopologyRegistry:
        """Get the topology registry."""
        return self._registry

    def GetTopology(
        self, request: GetTopologyRequest, context: grpc.ServicerContext
    ) -> TopologyResponse:
        """Get the node topology for a job."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else ""
        if not job_id:
            return TopologyResponse(
                version=make_version_header(),
                workers=[],
            )

        assignment = self._registry.get(job_id)
        if not assignment:
            return TopologyResponse(
                version=make_version_header(),
                workers=[],
            )

        # Convert internal positions to proto positions
        workers = [
            SyncWorkerPosition(
                worker_id=pos.node_id,
                address=f"{pos.node_id}:50053",
                dp_rank=pos.dp_rank,
                tp_rank=pos.tp_rank,
                pp_stage=pos.pp_stage,
                p2p_port=50053,
            )
            for pos in assignment.positions
        ]

        return TopologyResponse(
            version=make_version_header(),
            workers=workers,
            parallelism=ParallelismConfig(
                data_parallel=assignment.dp_degree,
                tensor_parallel=assignment.tp_degree,
                pipeline_parallel=assignment.pp_degree,
            ),
        )

    def AssignTopology(
        self, request: AssignTopologyRequest, context: grpc.ServicerContext
    ) -> AssignTopologyResponse:
        """Assign nodes to a 4D topology."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else str(uuid.uuid4())
        parallelism = request.parallelism or ParallelismConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=1
        )
        node_ids = list(request.worker_ids)

        try:
            assignment = self._registry.assign(
                job_id=job_id,
                node_ids=node_ids,
                dp_degree=parallelism.data_parallel or 1,
                tp_degree=parallelism.tensor_parallel or 1,
                pp_degree=parallelism.pipeline_parallel or 1,
            )

            # Convert to proto positions
            workers = [
                SyncWorkerPosition(
                    worker_id=pos.node_id,
                    address=f"{pos.node_id}:50053",
                    dp_rank=pos.dp_rank,
                    tp_rank=pos.tp_rank,
                    pp_stage=pos.pp_stage,
                    p2p_port=50053,
                )
                for pos in assignment.positions
            ]

            logger.info(_format_topology(job_id=job_id, assignment=assignment))
            return AssignTopologyResponse(
                version=make_version_header(),
                success=True,
                assignments=workers,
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
        """Get sync events for observability by aggregating from all workers.

        Queries each worker in the job's topology for their local sync events,
        merges them, filters by timestamp if specified, and returns sorted.

        Args:
            request: GetSyncEventsRequest with job_id, limit, and optional since.
            context: gRPC context.

        Returns:
            GetSyncEventsResponse with merged events from all workers.
        """
        del context

        if self._connection_pool is None:
            logger.debug("GetSyncEvents called but no connection pool configured")
            return GetSyncEventsResponse(
                version=make_version_header(),
                events=[],
            )

        # Get worker IDs to query - if job_id specified, use topology; otherwise all
        job_id = request.job_id.uuid if request.job_id else ""
        node_ids: list[str] = []

        if job_id:
            assignment = self._registry.get(job_id)
            if assignment:
                node_ids = [pos.node_id for pos in assignment.positions]
        else:
            # Query all registered nodes
            nodes = self._connection_pool.list_nodes()
            node_ids = [n.node_id for n in nodes]

        if not node_ids:
            return GetSyncEventsResponse(
                version=make_version_header(),
                events=[],
            )

        # Collect events from all workers
        all_events: list[SyncEvent] = []
        limit_per_worker = max(50, (request.limit // len(node_ids)) + 10) if request.limit else 100

        for node_id in node_ids:
            client = self._connection_pool.get_client(node_id)
            if client is None:
                logger.debug(f"No client for node {node_id}, skipping")
                continue

            try:
                worker_request = GetSyncEventsRequest(limit=limit_per_worker)
                if request.since:
                    worker_request.since.CopyFrom(request.since)

                response = client.worker.get_sync_events(worker_request)
                all_events.extend(response.events)
                logger.debug(f"Got {len(response.events)} events from {node_id}")

            except Exception as e:
                logger.warning(f"Failed to get sync events from {node_id}: {e}")
                continue

        # Filter by 'since' timestamp if provided
        if request.since and request.since.seconds > 0:
            since_ts = request.since.seconds + request.since.nanos / 1e9
            all_events = [
                e for e in all_events if e.timestamp.seconds + e.timestamp.nanos / 1e9 >= since_ts
            ]

        # Sort by timestamp (ascending)
        all_events.sort(key=lambda e: e.timestamp.seconds + e.timestamp.nanos / 1e9)

        # Apply limit
        limit = request.limit if request.limit > 0 else 1000
        all_events = all_events[:limit]

        logger.info(
            f"GetSyncEvents returning {len(all_events)} merged events from {len(node_ids)} workers"
        )

        return GetSyncEventsResponse(
            version=make_version_header(),
            events=all_events,
        )
