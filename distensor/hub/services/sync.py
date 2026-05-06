"""SyncService implementation for hub.

Manages node topology assignments for 4D parallel sync operations.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from distensor.comm.messages import make_version_header
from distensor.hub.registry.topology import (
    TopologyRegistry,
    format_dp_replicas,
    format_topology_assignment,
)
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
    from distensor.hub.registry.nodes import NodeRegistry
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.hub.services.control_channel import ControlChannelRouter

logger = logging.getLogger(__name__)


class SyncServiceImpl(SyncServiceServicer):
    """gRPC service for sync topology management."""

    def __init__(
        self,
        registry: TopologyRegistry | None = None,
        connection_pool: NodeConnectionPool | None = None,
        node_registry: NodeRegistry | None = None,
        control_router: ControlChannelRouter | None = None,
    ) -> None:
        """Initialize the sync service.

        Args:
            registry: Topology registry (optional, creates one if not provided).
            connection_pool: Connection pool for querying worker nodes
                (legacy, retained for the standalone in-process case where
                workers and hub share a network — not used when
                ``control_router`` is provided).
            node_registry: Node registry for resolving real endpoints.
            control_router: Worker-initiated reverse-tunnel router. When
                set (the production path), ``GetSyncEvents`` fans out over
                each worker's open control stream so NAT'd workers stay
                reachable from the hub (ADR-0006).
        """
        self._registry = registry or TopologyRegistry()
        self._connection_pool = connection_pool
        self._node_registry = node_registry
        self._control_router = control_router

    @property
    def registry(self) -> TopologyRegistry:
        """Get the topology registry."""
        return self._registry

    def _empty_topology_response(self) -> TopologyResponse:
        return TopologyResponse(
            version=make_version_header(),
            workers=[],
        )

    def _to_proto_workers(
        self, assignment: TopologyAssignment, node_registry=None
    ) -> list[SyncWorkerPosition]:
        registry = node_registry or self._node_registry
        workers = []
        for pos in assignment.positions:
            p2p_endpoint = f"{pos.node_id}:50053"
            public_address = pos.public_endpoint
            if registry is not None:
                node_info = registry.get(pos.node_id)
                if node_info is not None:
                    p2p_endpoint = node_info.p2p_endpoint or p2p_endpoint
                    public_address = node_info.public_endpoint or public_address
            workers.append(
                SyncWorkerPosition(
                    worker_id=pos.node_id,
                    address=p2p_endpoint,
                    dp_rank=pos.dp_rank,
                    tp_rank=pos.tp_rank,
                    pp_stage=pos.pp_stage,
                    p2p_port=50053,
                    public_address=public_address,
                )
            )
        return workers

    def GetTopology(
        self, request: GetTopologyRequest, context: grpc.ServicerContext
    ) -> TopologyResponse:
        """Get the node topology for a job."""
        del context  # unused

        job_id = request.job_id.uuid if request.job_id else ""
        if not job_id:
            return self._empty_topology_response()

        assignment = self._registry.get(job_id)
        if not assignment:
            return self._empty_topology_response()

        return TopologyResponse(
            version=make_version_header(),
            workers=self._to_proto_workers(assignment),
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

            logger.info(format_topology_assignment(job_id=job_id, assignment=assignment))
            logger.info(format_dp_replicas(assignment))
            return AssignTopologyResponse(
                version=make_version_header(),
                success=True,
                assignments=self._to_proto_workers(assignment),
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

    def _resolve_node_ids(self, job_id: str) -> list[str]:
        """Pick the workers we should fan out to."""
        if job_id:
            assignment = self._registry.get(job_id)
            return [pos.node_id for pos in assignment.positions] if assignment else []
        # No job filter: query every connected worker. Prefer the
        # reverse-tunnel router (the only source of truth for "the hub
        # actually has a path to this worker"), falling back to the
        # connection pool for the legacy in-network case.
        if self._control_router is not None:
            return self._control_router.connected_workers()
        if self._connection_pool is not None:
            return [n.node_id for n in self._connection_pool.list_nodes()]
        if self._node_registry is not None:
            return [n.node_id for n in self._node_registry.get_all()]
        return []

    def _fetch_events_from_worker(
        self, node_id: str, worker_request: GetSyncEventsRequest
    ) -> GetSyncEventsResponse | None:
        """Fan-out to a single worker, preferring the reverse tunnel."""
        if self._control_router is not None:
            return self._control_router.get_sync_events(node_id, worker_request)
        if self._connection_pool is not None:
            client = self._connection_pool.get_client(node_id)
            if client is None:
                logger.debug(f"No client for node {node_id}, skipping")
                return None
            return client.worker.get_sync_events(worker_request)
        return None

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

        # Get worker IDs to query - if job_id specified, use topology; otherwise all
        job_id = request.job_id.uuid if request.job_id else ""
        node_ids: list[str] = self._resolve_node_ids(job_id)

        if not node_ids:
            return GetSyncEventsResponse(
                version=make_version_header(),
                events=[],
            )

        # Collect events from all workers
        all_events: list[SyncEvent] = []
        limit_per_worker = max(50, (request.limit // len(node_ids)) + 10) if request.limit else 100

        for node_id in node_ids:
            try:
                worker_request = GetSyncEventsRequest(limit=limit_per_worker)
                if request.since:
                    worker_request.since.CopyFrom(request.since)
                response = self._fetch_events_from_worker(node_id, worker_request)
            except Exception as e:
                logger.warning(f"Failed to get sync events from {node_id}: {e}")
                continue
            if response is None:
                continue
            all_events.extend(response.events)
            logger.debug(f"Got {len(response.events)} events from {node_id}")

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
