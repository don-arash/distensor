"""JobService implementation for sandbox coordinator."""

import threading
import time
import uuid
from dataclasses import dataclass, field

from distensor.proto import Duration, JobId, Timestamp
from distensor.proto.services_pb2 import (
    CancelJobRequest,
    CancelJobResponse,
    GetJobStatusRequest,
    JobState,
    JobStatus,
    JobSummary,
    ListJobsRequest,
    ListJobsResponse,
    SubmitJobRequest,
    SubmitJobResponse,
)
from distensor.proto.services_pb2_grpc import JobServiceServicer


@dataclass
class JobRecord:
    job_id: str
    state: int = JobState.JOB_STATE_PENDING
    current_step: int = 0
    total_steps: int = 1000
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(self, total_steps: int = 1000) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = JobRecord(job_id=job_id, total_steps=total_steps)
        return job_id

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_state(self, job_id: str, state: int) -> bool:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].state = state
                if state == JobState.JOB_STATE_RUNNING and self._jobs[job_id].started_at is None:
                    self._jobs[job_id].started_at = time.time()
                return True
            return False

    def list_all(self, states: list[int] | None = None) -> list[JobRecord]:
        with self._lock:
            jobs = list(self._jobs.values())
        if states:
            jobs = [j for j in jobs if j.state in states]
        return jobs


class JobServiceImpl(JobServiceServicer):
    def __init__(self, registry: JobRegistry) -> None:
        self._registry = registry

    def SubmitJob(self, request: SubmitJobRequest, context) -> SubmitJobResponse:
        del request, context  # unused
        job_id = self._registry.create()
        self._registry.update_state(job_id, JobState.JOB_STATE_PENDING)
        return SubmitJobResponse(
            job_id=JobId(uuid=job_id),
            accepted=True,
            rejection_reason="",
        )

    def GetJobStatus(self, request: GetJobStatusRequest, context) -> JobStatus:
        del context  # unused
        job = self._registry.get(request.job_id.uuid)
        if job is None:
            return JobStatus(state=JobState.JOB_STATE_UNSPECIFIED)

        now = time.time()
        elapsed_seconds = int(now - job.created_at) if job.started_at else 0
        progress = job.current_step / job.total_steps if job.total_steps > 0 else 0.0

        return JobStatus(
            job_id=JobId(uuid=job.job_id),
            state=job.state,
            current_step=job.current_step,
            total_steps=job.total_steps,
            progress=progress,
            started_at=Timestamp(seconds=int(job.started_at)) if job.started_at else None,
            elapsed=Duration(seconds=elapsed_seconds),
        )

    def CancelJob(self, request: CancelJobRequest, context) -> CancelJobResponse:
        del context  # unused
        success = self._registry.update_state(request.job_id.uuid, JobState.JOB_STATE_CANCELLED)
        return CancelJobResponse(
            success=success,
            final_state=JobState.JOB_STATE_CANCELLED if success else JobState.JOB_STATE_UNSPECIFIED,
        )

    def ListJobs(self, request: ListJobsRequest, context) -> ListJobsResponse:
        del context  # unused
        states = list(request.states) if request.states else None
        jobs = self._registry.list_all(states)
        max_results = request.max_results if request.max_results > 0 else 100
        jobs = jobs[:max_results]

        summaries = [
            JobSummary(
                job_id=JobId(uuid=j.job_id),
                state=j.state,
                created_at=Timestamp(seconds=int(j.created_at)),
                current_step=j.current_step,
                total_steps=j.total_steps,
            )
            for j in jobs
        ]
        return ListJobsResponse(jobs=summaries)

