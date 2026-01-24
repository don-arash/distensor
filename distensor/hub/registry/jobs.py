"""Registry for tracking training jobs."""

import contextlib
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum


class JobState(IntEnum):
    """Job lifecycle states.

    Example:
        >>> from distensor.hub import JobState
        >>> JobState.RUNNING.value
        3
    """

    UNSPECIFIED = 0
    PENDING = 1  # Submitted, waiting for resources
    QUEUED = 2  # In queue, resources being allocated
    RUNNING = 3  # Actively training
    PAUSED = 4  # Temporarily paused
    COMPLETED = 5  # Successfully finished
    FAILED = 6  # Failed with error
    CANCELLED = 7  # Cancelled by user


@dataclass
class JobRecord:
    """Record of a training job.

    Attributes:
        job_id: Unique job identifier.
        user_id: User who submitted the job.
        state: Current job state.
        current_step: Current training step.
        total_steps: Total steps to complete.
        created_at: Job creation timestamp.
        started_at: When training started.
        completed_at: When training completed.
        parallel_config: 4D parallelism configuration.
        assigned_nodes: List of assigned node IDs.
        error_message: Error message if failed.
        metadata: Additional job metadata.

    Example:
        >>> from distensor.hub import JobRecord, JobState
        >>> record = JobRecord(job_id="job-1", user_id="user-1", state=JobState.PENDING)
        >>> record.state
        <JobState.PENDING: 1>
    """

    job_id: str
    user_id: str = ""
    state: JobState = JobState.PENDING
    current_step: int = 0
    total_steps: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    parallel_config: dict = field(default_factory=dict)
    assigned_nodes: list[str] = field(default_factory=list)
    error_message: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def progress(self) -> float:
        """Get completion progress as fraction."""
        if self.total_steps == 0:
            return 0.0
        return self.current_step / self.total_steps

    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time since start."""
        if self.started_at is None:
            return 0.0
        end = self.completed_at or time.time()
        return end - self.started_at


# Type alias for job state change callbacks
JobStateCallback = Callable[[str, JobState, JobState], None]


class JobRegistry:
    """Thread-safe registry of training jobs.

    Example:
        >>> from distensor.hub import JobRegistry, JobState
        >>> registry = JobRegistry()
        >>> job_id = registry.create(user_id="user-1", total_steps=100)
        >>> registry.update_state(job_id, JobState.RUNNING)
        True
    """

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self._callbacks: list[JobStateCallback] = []

    def create(
        self,
        user_id: str = "",
        total_steps: int = 0,
        parallel_config: dict | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Create a new job record.

        Returns:
            The new job ID.
        """
        job_id = str(uuid.uuid4())
        record = JobRecord(
            job_id=job_id,
            user_id=user_id,
            total_steps=total_steps,
            parallel_config=parallel_config or {},
            metadata=metadata or {},
        )
        with self._lock:
            self._jobs[job_id] = record
        self._notify_callbacks(job_id, JobState.UNSPECIFIED, JobState.PENDING)
        return job_id

    def get(self, job_id: str) -> JobRecord | None:
        """Get job record by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def update_state(
        self,
        job_id: str,
        state: JobState,
        error_message: str = "",
    ) -> bool:
        """Update job state.

        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False

            job = self._jobs[job_id]
            old_state = job.state
            job.state = state
            job.error_message = error_message

            # Set timestamps
            if state == JobState.RUNNING and job.started_at is None:
                job.started_at = time.time()
            elif state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
                job.completed_at = time.time()

        self._notify_callbacks(job_id, old_state, state)
        return True

    def update_progress(self, job_id: str, current_step: int) -> bool:
        """Update job training progress.

        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs[job_id].current_step = current_step
            return True

    def assign_nodes(self, job_id: str, node_ids: list[str]) -> bool:
        """Assign nodes to a job.

        Returns:
            True if job exists, False otherwise.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs[job_id].assigned_nodes = node_ids
            return True

    def list_all(self, states: list[JobState] | None = None) -> list[JobRecord]:
        """List all jobs, optionally filtered by state."""
        with self._lock:
            jobs = list(self._jobs.values())
        if states:
            jobs = [j for j in jobs if j.state in states]
        return jobs

    def list_by_user(self, user_id: str) -> list[JobRecord]:
        """List jobs for a specific user."""
        with self._lock:
            return [j for j in self._jobs.values() if j.user_id == user_id]

    def add_callback(self, callback: JobStateCallback) -> None:
        """Add job state change callback.

        Callback signature: (job_id: str, old_state: JobState, new_state: JobState)
        """
        self._callbacks.append(callback)

    def _notify_callbacks(
        self,
        job_id: str,
        old_state: JobState,
        new_state: JobState,
    ) -> None:
        """Notify callbacks of state change."""
        for callback in self._callbacks:
            with contextlib.suppress(Exception):
                callback(job_id, old_state, new_state)
