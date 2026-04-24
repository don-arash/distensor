"""Accounting service for disTensor cloud.

Handles usage tracking and ledger events (MVP: defer pricing/payouts).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from distensor.cloud.db.models import LedgerEvent, LedgerEventType, Worker

if TYPE_CHECKING:
    from datetime import datetime

    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


@dataclass
class UsageEvent:
    """Usage event to record in the ledger.

    Example:
        >>> from distensor.cloud.services.accounting import UsageEvent
        >>> event = UsageEvent(
        ...     run_id="6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d",
        ...     worker_id="3a1b2c3d-4e5f-6789-9abc-def012345678",
        ...     event_type="USAGE_HEARTBEAT",
        ...     duration_seconds=5.0,
        ... )
        >>> event.event_type
        'USAGE_HEARTBEAT'
    """

    run_id: str
    worker_id: str
    event_type: str  # "USAGE_START", "USAGE_END", "USAGE_HEARTBEAT", etc.
    duration_seconds: float = 0.0
    steps_completed: int = 0
    bytes_transferred: int = 0
    worker_signature: str | None = None
    metadata: dict | None = None


@dataclass
class UsageSummary:
    """Usage summary for a run.

    Example:
        >>> from distensor.cloud.services.accounting import UsageSummary
        >>> summary = UsageSummary(
        ...     run_id="run-1",
        ...     total_duration_seconds=120.0,
        ...     total_steps=1000,
        ...     total_bytes_transferred=2048,
        ...     worker_count=4,
        ...     event_count=12,
        ... )
        >>> summary.worker_count
        4
    """

    run_id: str
    total_duration_seconds: float
    total_steps: int
    total_bytes_transferred: int
    worker_count: int
    event_count: int
    total_flops: int = 0


@dataclass
class ProviderUsage:
    """Usage summary for a provider.

    Example:
        >>> from distensor.cloud.services.accounting import ProviderUsage
        >>> usage = ProviderUsage(
        ...     provider_id="provider-1",
        ...     total_duration_seconds=300.0,
        ...     total_steps=2000,
        ...     total_bytes_transferred=4096,
        ...     run_count=2,
        ...     worker_count=8,
        ... )
        >>> usage.run_count
        2
    """

    provider_id: str
    total_duration_seconds: float
    total_steps: int
    total_bytes_transferred: int
    run_count: int
    worker_count: int
    total_flops: int = 0


@dataclass
class DateRange:
    """Date range for queries.

    Example:
        >>> from datetime import datetime, timedelta
        >>> from distensor.cloud.services.accounting import DateRange
        >>> period = DateRange(start=datetime.utcnow(), end=datetime.utcnow() + timedelta(days=1))
        >>> period.start <= period.end
        True
    """

    start: datetime
    end: datetime


class AccountingService:
    """Service for usage tracking and ledger management.

    MVP: Tracks usage events only. Pricing and payouts are deferred.
    The ledger is append-only for auditability.

    Example:
        >>> from sqlalchemy import create_engine
        >>> from sqlalchemy.orm import sessionmaker
        >>> from distensor.cloud.services.accounting import AccountingService
        >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
        >>> Session = sessionmaker(bind=engine)
        >>> session = Session()
        >>> service = AccountingService(session)
    """

    def __init__(self, session: Session) -> None:
        """Initialize the accounting service.

        Args:
            session: Database session.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
        """
        self._session = session

    def record_usage_event(self, event: UsageEvent) -> str:
        """Record a usage event in the ledger.

        Args:
            event: Usage event to record.

        Returns:
            Event ID.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService, UsageEvent
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> event = UsageEvent(
            ...     run_id="6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d",
            ...     worker_id="3a1b2c3d-4e5f-6789-9abc-def012345678",
            ...     event_type="USAGE_START",
            ... )
            >>> event_id = service.record_usage_event(event)
        """
        run_uuid = uuid.UUID(event.run_id)
        worker_uuid = uuid.UUID(event.worker_id)

        try:
            event_type = LedgerEventType[event.event_type.upper()]
        except KeyError:
            event_type = LedgerEventType.USAGE_HEARTBEAT

        ledger_event = LedgerEvent(
            run_id=run_uuid,
            worker_id=worker_uuid,
            event_type=event_type,
            duration_seconds=event.duration_seconds,
            steps_completed=event.steps_completed,
            bytes_transferred=event.bytes_transferred,
            worker_signature=event.worker_signature,
            metadata_=event.metadata or {},
        )

        self._session.add(ledger_event)
        self._session.flush()

        logger.debug(
            f"Recorded {event.event_type} for run {event.run_id}, worker {event.worker_id}"
        )

        return str(ledger_event.id)

    def acknowledge_event(self, event_id: str) -> bool:
        """Mark an event as acknowledged by the trainer.

        Args:
            event_id: Event ID.

        Returns:
            True if acknowledged.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> acknowledged = service.acknowledge_event("6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d")
        """
        try:
            event_uuid = uuid.UUID(event_id)
        except ValueError:
            return False

        stmt = select(LedgerEvent).where(LedgerEvent.id == event_uuid)
        event = self._session.execute(stmt).scalar_one_or_none()

        if not event:
            return False

        event.trainer_acknowledged = True
        self._session.flush()
        return True

    def get_usage_summary(self, run_id: str) -> UsageSummary | None:
        """Get usage summary for a run.

        Args:
            run_id: Run ID.

        Returns:
            UsageSummary or None if no events.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> summary = service.get_usage_summary("run-1")
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return None

        stmt = select(
            func.sum(LedgerEvent.duration_seconds),
            func.sum(LedgerEvent.steps_completed),
            func.sum(LedgerEvent.bytes_transferred),
            func.count(func.distinct(LedgerEvent.worker_id)),
            func.count(LedgerEvent.id),
            func.coalesce(func.sum(LedgerEvent.flops), 0),
        ).where(LedgerEvent.run_id == run_uuid)

        result = self._session.execute(stmt).one()

        if result[4] == 0:  # No events
            return None

        return UsageSummary(
            run_id=run_id,
            total_duration_seconds=result[0] or 0.0,
            total_steps=result[1] or 0,
            total_bytes_transferred=result[2] or 0,
            worker_count=result[3] or 0,
            event_count=result[4] or 0,
            total_flops=int(result[5] or 0),
        )

    def get_run_events(
        self,
        run_id: str,
        event_types: list[str] | None = None,
        limit: int = 100,
    ) -> list[LedgerEvent]:
        """Get ledger events for a run.

        Args:
            run_id: Run ID.
            event_types: Optional filter by event types.
            limit: Maximum events to return.

        Returns:
            List of events.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> events = service.get_run_events("run-1", limit=10)
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return []

        stmt = select(LedgerEvent).where(LedgerEvent.run_id == run_uuid)

        if event_types:
            types = [LedgerEventType[t.upper()] for t in event_types]
            stmt = stmt.where(LedgerEvent.event_type.in_(types))

        stmt = stmt.order_by(LedgerEvent.timestamp.desc()).limit(limit)

        return list(self._session.execute(stmt).scalars().all())

    def get_provider_usage(
        self,
        provider_id: str,
        period: DateRange,
    ) -> ProviderUsage | None:
        """Get usage summary for a provider.

        Args:
            provider_id: Provider ID.
            period: Date range.

        Returns:
            ProviderUsage or None.

        Example:
            >>> from datetime import datetime, timedelta
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService, DateRange
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> period = DateRange(
            ...     start=datetime.utcnow() - timedelta(days=7),
            ...     end=datetime.utcnow(),
            ... )
            >>> usage = service.get_provider_usage("provider-1", period)
        """
        try:
            provider_uuid = uuid.UUID(provider_id)
        except ValueError:
            return None

        # Get all workers for provider
        worker_stmt = select(Worker.id).where(Worker.provider_id == provider_uuid)
        worker_ids = list(self._session.execute(worker_stmt).scalars())

        if not worker_ids:
            return None

        stmt = select(
            func.sum(LedgerEvent.duration_seconds),
            func.sum(LedgerEvent.steps_completed),
            func.sum(LedgerEvent.bytes_transferred),
            func.count(func.distinct(LedgerEvent.run_id)),
            func.count(func.distinct(LedgerEvent.worker_id)),
            func.coalesce(func.sum(LedgerEvent.flops), 0),
        ).where(
            LedgerEvent.worker_id.in_(worker_ids),
            LedgerEvent.timestamp >= period.start,
            LedgerEvent.timestamp <= period.end,
        )

        result = self._session.execute(stmt).one()

        return ProviderUsage(
            provider_id=provider_id,
            total_duration_seconds=result[0] or 0.0,
            total_steps=result[1] or 0,
            total_bytes_transferred=result[2] or 0,
            run_count=result[3] or 0,
            worker_count=result[4] or 0,
            total_flops=int(result[5] or 0),
        )

    def get_worker_usage(
        self,
        worker_id: str,
        period: DateRange,
    ) -> dict:
        """Get usage for a specific worker.

        Args:
            worker_id: Worker ID (UUID).
            period: Date range.

        Returns:
            Usage statistics dict.

        Example:
            >>> from datetime import datetime, timedelta
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService, DateRange
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> period = DateRange(
            ...     start=datetime.utcnow() - timedelta(days=1),
            ...     end=datetime.utcnow(),
            ... )
            >>> usage = service.get_worker_usage("worker-1", period)
        """
        try:
            worker_uuid = uuid.UUID(worker_id)
        except ValueError:
            return {}

        stmt = select(
            func.sum(LedgerEvent.duration_seconds),
            func.sum(LedgerEvent.steps_completed),
            func.sum(LedgerEvent.bytes_transferred),
            func.count(func.distinct(LedgerEvent.run_id)),
            func.count(LedgerEvent.id),
        ).where(
            LedgerEvent.worker_id == worker_uuid,
            LedgerEvent.timestamp >= period.start,
            LedgerEvent.timestamp <= period.end,
        )

        result = self._session.execute(stmt).one()

        return {
            "worker_id": worker_id,
            "total_duration_seconds": result[0] or 0.0,
            "total_steps": result[1] or 0,
            "total_bytes_transferred": result[2] or 0,
            "run_count": result[3] or 0,
            "event_count": result[4] or 0,
        }

    def export_audit_trail(
        self,
        run_id: str,
    ) -> list[dict]:
        """Export complete audit trail for a run.

        Used for dispute investigation.

        Args:
            run_id: Run ID.

        Returns:
            List of event dicts.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.accounting import AccountingService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AccountingService(Session())
            >>> events = service.export_audit_trail("run-1")
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return []

        stmt = (
            select(LedgerEvent)
            .where(LedgerEvent.run_id == run_uuid)
            .order_by(LedgerEvent.timestamp.asc())
        )
        events = self._session.execute(stmt).scalars().all()

        return [
            {
                "id": str(e.id),
                "run_id": str(e.run_id),
                "worker_id": str(e.worker_id),
                "event_type": e.event_type.name,
                "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                "duration_seconds": e.duration_seconds,
                "steps_completed": e.steps_completed,
                "bytes_transferred": e.bytes_transferred,
                "worker_signature": e.worker_signature,
                "trainer_acknowledged": e.trainer_acknowledged,
                "metadata": e.metadata_,
            }
            for e in events
        ]
