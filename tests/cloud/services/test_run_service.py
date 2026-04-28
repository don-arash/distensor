"""Tests for RunService.update_progress — focusing on STEP_COMPLETED ledger emission."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from distensor.cloud.db.models import (
    LedgerEvent,
    LedgerEventType,
    Run,
    RunStatus,
    User,
)
from distensor.cloud.services.run import RunService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def _seed_run(session: Session) -> tuple[str, str]:
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="Trainer")
    session.add(user)
    session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    session.add(run)
    session.flush()
    return str(run.id), str(user.id)


def test_update_progress_advances_current_step(db_session):
    run_id, _ = _seed_run(db_session)
    svc = RunService(db_session)

    ok = svc.update_progress(run_id, step=5)

    assert ok is True
    run = db_session.execute(select(Run).where(Run.id == uuid.UUID(run_id))).scalar_one()
    assert run.current_step == 5


def test_update_progress_emits_step_completed_ledger_event(db_session):
    run_id, _ = _seed_run(db_session)
    svc = RunService(db_session)

    svc.update_progress(run_id, step=1, loss=2.5, grad_norm=0.3, flops=1_000_000_000)

    events = (
        db_session.execute(select(LedgerEvent).where(LedgerEvent.run_id == uuid.UUID(run_id)))
        .scalars()
        .all()
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.event_type == LedgerEventType.STEP_COMPLETED
    assert ev.steps_completed == 1  # incremental since last update (prev=0 → now=1)
    assert ev.flops == 1_000_000_000
    assert ev.metadata_["loss"] == pytest.approx(2.5)
    assert ev.metadata_["grad_norm"] == pytest.approx(0.3)


def test_update_progress_steps_completed_is_incremental(db_session):
    run_id, _ = _seed_run(db_session)
    svc = RunService(db_session)

    svc.update_progress(run_id, step=5, loss=1.0)
    svc.update_progress(run_id, step=8, loss=0.9)

    events = (
        db_session.execute(
            select(LedgerEvent)
            .where(LedgerEvent.run_id == uuid.UUID(run_id))
            .order_by(LedgerEvent.timestamp)
        )
        .scalars()
        .all()
    )
    assert len(events) == 2
    assert events[0].steps_completed == 5  # 0 → 5
    assert events[1].steps_completed == 3  # 5 → 8


def test_update_progress_no_ledger_event_when_step_not_advanced(db_session):
    """Idempotent retry — same step number submitted twice emits one event."""
    run_id, _ = _seed_run(db_session)
    svc = RunService(db_session)

    svc.update_progress(run_id, step=5, loss=1.0)
    svc.update_progress(run_id, step=5, loss=1.0)  # duplicate

    events = (
        db_session.execute(select(LedgerEvent).where(LedgerEvent.run_id == uuid.UUID(run_id)))
        .scalars()
        .all()
    )
    assert len(events) == 1


def test_update_progress_rejects_backwards_step(db_session):
    run_id, _ = _seed_run(db_session)
    svc = RunService(db_session)

    svc.update_progress(run_id, step=10, loss=1.0)
    ok = svc.update_progress(run_id, step=3, loss=1.0)  # out of order

    assert ok is False
    run = db_session.execute(select(Run).where(Run.id == uuid.UUID(run_id))).scalar_one()
    assert run.current_step == 10  # unchanged


def test_get_run_works_from_fresh_session(db_engine, db_session):
    """Regression for #61: status arrives as int from a fresh session.

    The seeding session caches RunStatus.PENDING in its identity map, so
    `_to_run_info` worked when the same session also fetched the row.
    A new session reads `status` as a plain int from the database, and
    `int.name` raised AttributeError.
    """
    run_id, user_id = _seed_run(db_session)
    db_session.commit()

    factory = sessionmaker(bind=db_engine, expire_on_commit=False, future=True)
    fresh = factory()
    try:
        info = RunService(fresh).get_run(run_id, user_id=user_id)
    finally:
        fresh.close()

    assert info is not None
    assert info.status == "RUNNING"
