"""Tests for AccountingService aggregations — focus on FLOPs totals (issue #57)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from distensor.cloud.db.models import (
    LedgerEvent,
    LedgerEventType,
    Provider,
    Run,
    RunStatus,
    User,
    Worker,
)
from distensor.cloud.services.accounting import AccountingService, DateRange

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def _seed(session: Session) -> tuple[User, Provider, Worker, Run]:
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="T")
    provider = Provider(email=f"p-{uuid.uuid4().hex[:8]}@example.com", name="P")
    session.add_all([user, provider])
    session.flush()
    worker = Worker(
        provider_id=provider.id,
        node_id=f"n-{uuid.uuid4().hex[:8]}",
        endpoint="localhost:50051",
    )
    session.add(worker)
    session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    session.add(run)
    session.flush()
    return user, provider, worker, run


def test_run_usage_summary_sums_flops(db_session):
    _, _, worker, run = _seed(db_session)
    for flops in (1_000_000, 2_000_000, 3_000_000):
        db_session.add(
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=flops,
            )
        )
    db_session.flush()

    summary = AccountingService(db_session).get_usage_summary(str(run.id))
    assert summary is not None
    assert summary.total_flops == 6_000_000


def test_run_usage_summary_missing_flops_treated_as_zero(db_session):
    _, _, worker, run = _seed(db_session)
    # One STEP_COMPLETED with flops, one USAGE_HEARTBEAT without.
    db_session.add_all(
        [
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=5_000_000,
            ),
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.USAGE_HEARTBEAT,
                duration_seconds=10.0,
            ),
        ]
    )
    db_session.flush()

    summary = AccountingService(db_session).get_usage_summary(str(run.id))
    assert summary is not None
    assert summary.total_flops == 5_000_000


def test_provider_usage_sums_flops(db_session):
    _, provider, worker, run = _seed(db_session)
    now = datetime.now(timezone.utc)
    db_session.add_all(
        [
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=10_000_000,
                timestamp=now,
            ),
            LedgerEvent(
                run_id=run.id,
                worker_id=worker.id,
                event_type=LedgerEventType.STEP_COMPLETED,
                steps_completed=1,
                flops=20_000_000,
                timestamp=now,
            ),
        ]
    )
    db_session.flush()

    usage = AccountingService(db_session).get_provider_usage(
        str(provider.id),
        DateRange(start=now - timedelta(days=1), end=now + timedelta(days=1)),
    )
    assert usage is not None
    assert usage.total_flops == 30_000_000
