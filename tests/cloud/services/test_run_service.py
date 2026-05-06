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


def test_get_history_returns_step_ordered_points(db_session):
    run_id, user_id = _seed_run(db_session)
    svc = RunService(db_session)

    svc.update_progress(run_id, step=1, loss=2.0, grad_norm=0.4, flops=100)
    svc.update_progress(run_id, step=3, loss=1.5, grad_norm=0.3, flops=200)
    svc.update_progress(run_id, step=4, loss=1.2, grad_norm=0.25, flops=50)

    history = svc.get_history(run_id, user_id=user_id)
    assert history is not None
    steps = [p.step for p in history.points]
    assert steps == [1, 3, 4]
    losses = [p.loss for p in history.points]
    assert losses == pytest.approx([2.0, 1.5, 1.2])
    # flops_cumulative is a running sum.
    assert [p.flops_cumulative for p in history.points] == [100, 300, 350]
    assert history.total_events == 3


def test_get_history_filters_step_range(db_session):
    run_id, user_id = _seed_run(db_session)
    svc = RunService(db_session)

    for i in range(1, 11):
        svc.update_progress(run_id, step=i, loss=float(10 - i))

    history = svc.get_history(run_id, user_id=user_id, from_step=4, to_step=7)
    assert history is not None
    assert [p.step for p in history.points] == [4, 5, 6, 7]


def test_get_history_downsamples_long_runs(db_session):
    run_id, user_id = _seed_run(db_session)
    svc = RunService(db_session)

    n = 1000
    for i in range(1, n + 1):
        svc.update_progress(run_id, step=i, loss=1.0 / i, flops=1)

    history = svc.get_history(run_id, user_id=user_id, max_points=100)
    assert history is not None
    # Result must respect the cap and preserve the last point.
    assert len(history.points) <= 100 + 1  # +1 because tail is appended
    assert history.points[-1].step == n
    assert history.total_events == n


def test_get_history_returns_none_for_unknown_run(db_session):
    svc = RunService(db_session)
    assert svc.get_history(str(uuid.uuid4())) is None


def test_get_history_enforces_ownership(db_session):
    run_id, _ = _seed_run(db_session)
    other_user = User(email=f"other-{uuid.uuid4().hex[:8]}@example.com", name="Other")
    db_session.add(other_user)
    db_session.flush()

    svc = RunService(db_session)
    svc.update_progress(run_id, step=1, loss=1.0)

    assert svc.get_history(run_id, user_id=str(other_user.id)) is None
