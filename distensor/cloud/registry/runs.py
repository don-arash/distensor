"""Postgres-backed run registry for production cloud.

This module implements the RunRegistryInterface using PostgreSQL for durable
storage of training run records.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import Run, RunStatus
from distensor.hub.registry.jobs import JobRecord, JobState

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    pass

logger = logging.getLogger(__name__)


class PostgresRunRegistry:
    """Postgres-backed run registry for production deployments.

    Implements RunRegistryInterface using PostgreSQL for durable storage.
    """

    def __init__(self, session: Session) -> None:
        """Initialize the Postgres run registry.

        Args:
            session: SQLAlchemy database session.
        """
        self._session = session

    def create(
        self,
        user_id: str = "",
        total_steps: int = 0,
        parallel_config: dict | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Create a new run record.

        Args:
            user_id: User who submitted the run.
            total_steps: Total training steps.
            parallel_config: 4D parallelism configuration.
            metadata: Additional metadata.

        Returns:
            The new run ID.
        """
        run_id = uuid.uuid4()

        # Convert user_id string to UUID if provided
        user_uuid = uuid.UUID(user_id) if user_id else uuid.uuid4()

        run = Run(
            id=run_id,
            user_id=user_uuid,
            total_steps=total_steps,
            parallel_config=parallel_config or {},
            metadata_=metadata or {},
            status=RunStatus.PENDING,
        )

        self._session.add(run)
        self._session.flush()

        logger.debug(f"Created run {run_id}")
        return str(run_id)

    def get(self, run_id: str) -> JobRecord | None:
        """Get run record by ID.

        Args:
            run_id: Run identifier.

        Returns:
            JobRecord or None if not found.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return None

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if run is None:
            return None

        return self._run_to_job_record(run)

    def update_state(
        self,
        run_id: str,
        state: JobState,
        error_message: str = "",
    ) -> bool:
        """Update run state.

        Args:
            run_id: Run identifier.
            state: New state.
            error_message: Error message if failed.

        Returns:
            True if run exists, False otherwise.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if run is None:
            return False

        run.status = RunStatus(state.value)
        run.error_message = error_message

        now = datetime.now(timezone.utc)

        if state == JobState.RUNNING and run.started_at is None:
            run.started_at = now
        elif state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
            run.completed_at = now

        self._session.flush()
        logger.debug(f"Updated run {run_id} to state {state.name}")
        return True

    def update_progress(self, run_id: str, current_step: int) -> bool:
        """Update run training progress.

        Args:
            run_id: Run identifier.
            current_step: Current training step.

        Returns:
            True if run exists, False otherwise.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if run is None:
            return False

        run.current_step = current_step
        self._session.flush()
        return True

    def assign_nodes(self, run_id: str, node_ids: list[str]) -> bool:
        """Assign nodes to a run.

        Note: In production, this would create Allocation records.
        For interface compatibility, we store in metadata.

        Args:
            run_id: Run identifier.
            node_ids: List of node IDs.

        Returns:
            True if run exists, False otherwise.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if run is None:
            return False

        # Store in metadata for compatibility
        run.metadata_ = {**run.metadata_, "assigned_nodes": node_ids}
        self._session.flush()
        return True

    def list_all(self, states: list[JobState] | None = None) -> list[JobRecord]:
        """List all runs, optionally filtered by state.

        Args:
            states: Optional list of states to filter by.

        Returns:
            List of run records.
        """
        stmt = select(Run)

        if states:
            status_values = [RunStatus(s.value) for s in states]
            stmt = stmt.where(Run.status.in_(status_values))

        runs = self._session.execute(stmt).scalars().all()
        return [self._run_to_job_record(r) for r in runs]

    def list_by_user(self, user_id: str) -> list[JobRecord]:
        """List runs for a specific user.

        Args:
            user_id: User identifier.

        Returns:
            List of run records for the user.
        """
        try:
            user_uuid = uuid.UUID(user_id)
        except ValueError:
            return []

        stmt = select(Run).where(Run.user_id == user_uuid)
        runs = self._session.execute(stmt).scalars().all()
        return [self._run_to_job_record(r) for r in runs]

    def _run_to_job_record(self, run: Run) -> JobRecord:
        """Convert a Run model to JobRecord.

        Args:
            run: Run database model.

        Returns:
            JobRecord instance.
        """
        return JobRecord(
            job_id=str(run.id),
            user_id=str(run.user_id),
            state=JobState(RunStatus(run.status).value),
            current_step=run.current_step,
            total_steps=run.total_steps,
            created_at=run.created_at.timestamp() if run.created_at else 0.0,
            started_at=run.started_at.timestamp() if run.started_at else None,
            completed_at=run.completed_at.timestamp() if run.completed_at else None,
            parallel_config=run.parallel_config or {},
            assigned_nodes=run.metadata_.get("assigned_nodes", []),
            error_message=run.error_message,
            metadata={k: str(v) for k, v in run.metadata_.items() if k != "assigned_nodes"},
        )
