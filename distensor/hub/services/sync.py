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
    SyncWorkerPosition,
    TopologyResponse,
)
from distensor.proto.services_pb2_grpc import SyncServiceServicer

if TYPE_CHECKING:
    import grpc

logger = logging.getLogger(__name__)


class SyncServiceImpl(SyncServiceServicer):
    """gRPC service for sync topology management."""

    def __init__(self, registry: TopologyRegistry | None = None) -> None:
        """Initialize the sync service.

        Args:
            registry: Topology registry (optional, creates one if not provided).
        """
        self._registry = registry or TopologyRegistry()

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

            logger.info(f"Assigned topology for job {job_id}: {len(workers)} nodes")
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
        """Get sync events for observability."""
        del request, context  # unused for now
        # Events are not stored in TopologyRegistry, return empty
        return GetSyncEventsResponse(
            version=make_version_header(),
            events=[],
        )
