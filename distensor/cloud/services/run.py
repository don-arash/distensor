"""Run service for disTensor cloud.

Manages training run lifecycle.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import LedgerEvent, LedgerEventType, Run, RunStatus

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


@dataclass
class RunConfig:
    """Configuration for a training run.

    Example:
        >>> from distensor.cloud.services.run import RunConfig
        >>> config = RunConfig(total_steps=1000, parallel_config={"dp": 2})
        >>> config.total_steps
        1000
    """

    total_steps: int = 0
    parallel_config: dict | None = None
    required_distensor_version: str = ""
    required_protocol_version: int = 0
    storage: dict | None = None
    metadata: dict | None = None


@dataclass
class RunFilters:
    """Filters for listing runs.

    Example:
        >>> from distensor.cloud.services.run import RunFilters
        >>> filters = RunFilters(statuses=["RUNNING"], limit=20, offset=0)
        >>> filters.limit
        20
    """

    statuses: list[str] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int = 100
    offset: int = 0


@dataclass
class RunInfo:
    """Run information for API responses.

    Example:
        >>> from distensor.cloud.services.run import RunInfo
        >>> info = RunInfo(
        ...     id="run-1",
        ...     user_id="user-1",
        ...     status="PENDING",
        ...     current_step=0,
        ...     total_steps=100,
        ...     progress=0.0,
        ...     error_message="",
        ...     checkpoint_uri=None,
        ...     logs_uri=None,
        ...     parallel_config={},
        ...     created_at=1700000000.0,
        ...     started_at=None,
        ...     completed_at=None,
        ...     metadata={},
        ... )
        >>> info.status
        'PENDING'
    """

    id: str
    user_id: str
    status: str
    current_step: int
    total_steps: int
    progress: float
    error_message: str
    checkpoint_uri: str | None
    logs_uri: str | None
    parallel_config: dict
    created_at: float
    started_at: float | None
    completed_at: float | None
    metadata: dict


class RunService:
    """Service for training run lifecycle management.

    Handles run creation, status updates, progress tracking, and multi-tenant access.

    Example:
        >>> from sqlalchemy import create_engine
        >>> from sqlalchemy.orm import sessionmaker
        >>> from distensor.cloud.services.run import RunService
        >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
        >>> Session = sessionmaker(bind=engine)
        >>> service = RunService(Session())
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
    ) -> None:
        """Initialize the run service.

        Args:
            session: Database session.
            redis: Optional Redis client for events.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
        """
        self._session = session
        self._redis = redis

    def create_run(self, user_id: str, config: RunConfig) -> RunInfo:
        """Create a new training run.

        Args:
            user_id: User ID (trainer).
            config: Run configuration.

        Returns:
            RunInfo for the created run.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunConfig, RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> run = service.create_run("user-1", RunConfig(total_steps=10))
        """
        user_uuid = uuid.UUID(user_id)

        run_cfg: dict = {}
        if config.storage:
            run_cfg["storage"] = config.storage

        # Build checkpoint/logs URIs from user-provided storage config.
        checkpoint_uri = None
        logs_uri = None
        if config.storage:
            s = config.storage
            base = f"s3://{s['bucket']}"
            prefix = f"/{s['prefix']}" if s.get("prefix") else ""
            checkpoint_uri = f"{base}{prefix}/runs/{{run_id}}/checkpoints"
            logs_uri = f"{base}{prefix}/runs/{{run_id}}/logs"

        run = Run(
            user_id=user_uuid,
            total_steps=config.total_steps,
            parallel_config=config.parallel_config or {},
            run_config=run_cfg,
            required_distensor_version=config.required_distensor_version,
            required_protocol_version=config.required_protocol_version,
            metadata_=config.metadata or {},
            status=RunStatus.PENDING,
        )

        self._session.add(run)
        self._session.flush()

        # Resolve {run_id} placeholder in storage URIs now that we have the ID.
        if checkpoint_uri:
            run.checkpoint_uri = checkpoint_uri.format(run_id=run.id)
        if logs_uri:
            run.logs_uri = logs_uri.format(run_id=run.id)

        logger.info(f"Created run {run.id} for user {user_id}")

        # Publish event
        if self._redis:
            self._redis.publish_run_event(
                str(run.id),
                "created",
                {"status": "PENDING"},
            )

        return self._to_run_info(run)

    def get_run(self, run_id: str, user_id: str | None = None) -> RunInfo | None:
        """Get a run by ID.

        Args:
            run_id: Run ID.
            user_id: Optional user ID for access control.

        Returns:
            RunInfo or None if not found/unauthorized.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> run = service.get_run("run-1", user_id="user-1")
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return None

        stmt = select(Run).where(Run.id == run_uuid)

        # Multi-tenant access control
        if user_id:
            user_uuid = uuid.UUID(user_id)
            stmt = stmt.where(Run.user_id == user_uuid)

        run = self._session.execute(stmt).scalar_one_or_none()

        if not run:
            return None

        return self._to_run_info(run)

    def list_runs(
        self,
        user_id: str,
        filters: RunFilters | None = None,
    ) -> list[RunInfo]:
        """List runs for a user.

        Args:
            user_id: User ID.
            filters: Optional filters.

        Returns:
            List of runs.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunFilters, RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> runs = service.list_runs("user-1", RunFilters(limit=5))
        """
        user_uuid = uuid.UUID(user_id)
        filters = filters or RunFilters()

        stmt = select(Run).where(Run.user_id == user_uuid)

        if filters.statuses:
            status_enums = [RunStatus[s.upper()] for s in filters.statuses]
            stmt = stmt.where(Run.status.in_(status_enums))
        if filters.created_after:
            stmt = stmt.where(Run.created_at >= filters.created_after)
        if filters.created_before:
            stmt = stmt.where(Run.created_at <= filters.created_before)

        stmt = stmt.order_by(Run.created_at.desc())
        stmt = stmt.offset(filters.offset).limit(filters.limit)

        runs = self._session.execute(stmt).scalars().all()
        return [self._to_run_info(r) for r in runs]

    def update_status(
        self,
        run_id: str,
        status: str,
        error_message: str = "",
    ) -> bool:
        """Update run status.

        Args:
            run_id: Run ID.
            status: New status (e.g., "RUNNING", "COMPLETED").
            error_message: Optional error message.

        Returns:
            True if updated.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> updated = service.update_status("run-1", "RUNNING")
        """
        try:
            run_uuid = uuid.UUID(run_id)
            new_status = RunStatus[status.upper()]
        except (ValueError, KeyError):
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if not run:
            return False

        old_status = run.status
        run.status = new_status
        run.error_message = error_message

        now = datetime.now(timezone.utc)

        if new_status == RunStatus.RUNNING and run.started_at is None:
            run.started_at = now
        elif new_status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            run.completed_at = now

        self._session.flush()

        logger.info(f"Run {run_id} status: {old_status.name} -> {new_status.name}")

        # Publish event
        if self._redis:
            self._redis.publish_run_event(
                run_id,
                "status_change",
                {
                    "old_status": old_status.name,
                    "new_status": new_status.name,
                    "error_message": error_message,
                },
            )

        return True

    def update_progress(
        self,
        run_id: str,
        step: int,
        checkpoint_uri: str | None = None,
        *,
        loss: float | None = None,
        grad_norm: float | None = None,
        flops: int | None = None,
        worker_id: str | None = None,
    ) -> bool:
        """Update run progress and emit a STEP_COMPLETED ledger event.

        ``step`` is the cumulative step number the trainer has now reached.
        ``steps_completed`` on the emitted ledger event is the delta since
        the previous call. Backwards or duplicate steps are rejected/no-op
        so retries from the trainer are safe.

        Args:
            run_id: Run ID.
            step: Cumulative training step just completed.
            checkpoint_uri: Optional latest checkpoint URI.
            loss: Optional per-step loss value (stored in ledger metadata).
            grad_norm: Optional per-step gradient norm.
            flops: Optional FLOPs consumed in this step window.
            worker_id: Optional originating worker for ledger attribution.

        Returns:
            True if the run advanced (a ledger event was written);
            False if the step is not greater than the current step or
            the run is not found.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()
        if not run:
            return False

        prev_step = run.current_step or 0
        if step <= prev_step:
            return False

        delta = step - prev_step
        run.current_step = step
        if checkpoint_uri:
            run.checkpoint_uri = checkpoint_uri

        worker_uuid: uuid.UUID | None = None
        if worker_id is not None:
            try:
                worker_uuid = uuid.UUID(worker_id)
            except ValueError:
                worker_uuid = None

        metadata: dict = {}
        if loss is not None:
            metadata["loss"] = float(loss)
        if grad_norm is not None:
            metadata["grad_norm"] = float(grad_norm)

        self._session.add(
            LedgerEvent(
                run_id=run_uuid,
                worker_id=worker_uuid,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=delta,
                flops=flops,
                metadata_=metadata,
            )
        )
        self._session.flush()

        if self._redis:
            self._redis.publish_run_event(
                run_id,
                "progress",
                {
                    "step": step,
                    "total_steps": run.total_steps,
                    "progress": run.progress,
                    "checkpoint_uri": checkpoint_uri,
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "flops": flops,
                },
            )

        return True

    def set_checkpoint_uri(self, run_id: str, uri: str) -> bool:
        """Set the latest checkpoint URI.

        Args:
            run_id: Run ID.
            uri: Checkpoint URI.

        Returns:
            True if updated.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> updated = service.set_checkpoint_uri("run-1", "s3://bucket/checkpoint.pt")
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if not run:
            return False

        run.checkpoint_uri = uri
        self._session.flush()
        return True

    def set_logs_uri(self, run_id: str, uri: str) -> bool:
        """Set the logs URI.

        Args:
            run_id: Run ID.
            uri: Logs URI.

        Returns:
            True if updated.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> updated = service.set_logs_uri("run-1", "s3://bucket/logs/")
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return False

        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()

        if not run:
            return False

        run.logs_uri = uri
        self._session.flush()
        return True

    def cancel_run(self, run_id: str, user_id: str) -> bool:
        """Cancel a run.

        Args:
            run_id: Run ID.
            user_id: User ID (for access control).

        Returns:
            True if cancelled.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.run import RunService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = RunService(Session())
            >>> cancelled = service.cancel_run("run-1", "user-1")
        """
        try:
            run_uuid = uuid.UUID(run_id)
            user_uuid = uuid.UUID(user_id)
        except ValueError:
            return False

        stmt = select(Run).where(
            Run.id == run_uuid,
            Run.user_id == user_uuid,
            Run.status.in_([RunStatus.PENDING, RunStatus.QUEUED, RunStatus.RUNNING]),
        )
        run = self._session.execute(stmt).scalar_one_or_none()

        if not run:
            return False

        run.status = RunStatus.CANCELLED
        run.completed_at = datetime.now(timezone.utc)
        self._session.flush()

        logger.info(f"Cancelled run {run_id}")

        if self._redis:
            self._redis.publish_run_event(
                run_id,
                "cancelled",
                {"user_id": user_id},
            )

        return True

    def _to_run_info(self, run: Run) -> RunInfo:
        """Convert Run model to RunInfo.

        Args:
            run: Run model.

        Returns:
            RunInfo.
        """
        return RunInfo(
            id=str(run.id),
            user_id=str(run.user_id),
            status=RunStatus(run.status).name,
            current_step=run.current_step,
            total_steps=run.total_steps,
            progress=run.progress,
            error_message=run.error_message,
            checkpoint_uri=run.checkpoint_uri,
            logs_uri=run.logs_uri,
            parallel_config=run.parallel_config or {},
            created_at=run.created_at.timestamp() if run.created_at else 0,
            started_at=run.started_at.timestamp() if run.started_at else None,
            completed_at=run.completed_at.timestamp() if run.completed_at else None,
            metadata=run.metadata_ or {},
        )
