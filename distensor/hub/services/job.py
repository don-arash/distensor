"""JobService implementation for hub."""

import logging
import time
from typing import TYPE_CHECKING

from distensor.hub.registry.jobs import JobRegistry, JobState
from distensor.proto import Duration, JobId, Timestamp
from distensor.proto.services_pb2 import (
    CancelJobRequest,
    CancelJobResponse,
    GetJobStatusRequest,
    JobStatus,
    JobSummary,
    ListJobsRequest,
    ListJobsResponse,
    SubmitJobRequest,
    SubmitJobResponse,
)
from distensor.proto.services_pb2 import (
    JobState as ProtoJobState,
)
from distensor.proto.services_pb2_grpc import JobServiceServicer

if TYPE_CHECKING:
    import grpc

logger = logging.getLogger(__name__)


def _to_proto_state(state: JobState) -> int:
    """Convert internal JobState to proto JobState."""
    mapping = {
        JobState.UNSPECIFIED: ProtoJobState.JOB_STATE_UNSPECIFIED,
        JobState.PENDING: ProtoJobState.JOB_STATE_PENDING,
        JobState.QUEUED: ProtoJobState.JOB_STATE_QUEUED,
        JobState.RUNNING: ProtoJobState.JOB_STATE_RUNNING,
        JobState.PAUSED: ProtoJobState.JOB_STATE_PAUSED,
        JobState.COMPLETED: ProtoJobState.JOB_STATE_COMPLETED,
        JobState.FAILED: ProtoJobState.JOB_STATE_FAILED,
        JobState.CANCELLED: ProtoJobState.JOB_STATE_CANCELLED,
    }
    return mapping.get(state, ProtoJobState.JOB_STATE_UNSPECIFIED)


class JobServiceImpl(JobServiceServicer):
    """JobService implementation that manages job lifecycle."""

    def __init__(self, registry: JobRegistry) -> None:
        """Initialize the job service.

        Args:
            registry: Job registry to use.
        """
        self._registry = registry

    def SubmitJob(
        self, request: SubmitJobRequest, context: "grpc.ServicerContext"
    ) -> SubmitJobResponse:
        """Submit a new training job."""
        del context  # unused
        total_steps = request.config.num_steps if request.HasField("config") else 1000
        job_id = self._registry.create(total_steps=total_steps)
        logger.info(f"Job submitted: {job_id}")
        return SubmitJobResponse(
            job_id=JobId(uuid=job_id),
            accepted=True,
            rejection_reason="",
        )

    def GetJobStatus(
        self, request: GetJobStatusRequest, context: "grpc.ServicerContext"
    ) -> JobStatus:
        """Get status of a job."""
        del context  # unused
        job = self._registry.get(request.job_id.uuid)
        if job is None:
            return JobStatus(state=ProtoJobState.JOB_STATE_UNSPECIFIED)

        now = time.time()
        elapsed_seconds = int(now - job.created_at) if job.started_at else 0
        progress = job.progress

        return JobStatus(
            job_id=JobId(uuid=job.job_id),
            state=_to_proto_state(job.state),
            current_step=job.current_step,
            total_steps=job.total_steps,
            progress=progress,
            started_at=(Timestamp(seconds=int(job.started_at)) if job.started_at else None),
            elapsed=Duration(seconds=elapsed_seconds),
        )

    def CancelJob(
        self, request: CancelJobRequest, context: "grpc.ServicerContext"
    ) -> CancelJobResponse:
        """Cancel a running job."""
        del context  # unused
        success = self._registry.update_state(request.job_id.uuid, JobState.CANCELLED)
        logger.info(f"Job cancelled: {request.job_id.uuid} success={success}")
        return CancelJobResponse(
            success=success,
            final_state=(
                ProtoJobState.JOB_STATE_CANCELLED
                if success
                else ProtoJobState.JOB_STATE_UNSPECIFIED
            ),
        )

    def ListJobs(
        self, request: ListJobsRequest, context: "grpc.ServicerContext"
    ) -> ListJobsResponse:
        """List jobs with optional filtering."""
        del context  # unused
        # Convert proto states to internal states
        states = None
        if request.states:
            state_mapping = {
                ProtoJobState.JOB_STATE_PENDING: JobState.PENDING,
                ProtoJobState.JOB_STATE_QUEUED: JobState.QUEUED,
                ProtoJobState.JOB_STATE_RUNNING: JobState.RUNNING,
                ProtoJobState.JOB_STATE_PAUSED: JobState.PAUSED,
                ProtoJobState.JOB_STATE_COMPLETED: JobState.COMPLETED,
                ProtoJobState.JOB_STATE_FAILED: JobState.FAILED,
                ProtoJobState.JOB_STATE_CANCELLED: JobState.CANCELLED,
            }
            states = [state_mapping.get(s) for s in request.states if s in state_mapping]

        jobs = self._registry.list_all(states)
        max_results = request.max_results if request.max_results > 0 else 100
        jobs = jobs[:max_results]

        summaries = [
            JobSummary(
                job_id=JobId(uuid=j.job_id),
                state=_to_proto_state(j.state),
                created_at=Timestamp(seconds=int(j.created_at)),
                current_step=j.current_step,
                total_steps=j.total_steps,
            )
            for j in jobs
        ]
        return ListJobsResponse(jobs=summaries)
