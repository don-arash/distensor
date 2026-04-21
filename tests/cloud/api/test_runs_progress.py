"""Endpoint-level tests for ``PATCH /runs/{id}/progress``.

We drive the route handler directly rather than through ``TestClient``. Two
reasons:

1. ``TestClient`` runs the handler on a starlette worker thread; our SQLite
   test DB is single-connection and not thread-safe for the same Session.
2. ``RunService._to_run_info`` calls ``run.status.name`` — fine when the ORM
   identity map still holds the Python ``RunStatus`` (IntEnum) we assigned
   at seed time, but fails when the ``Integer`` column is freshly fetched
   as a plain ``int``. Reusing the seeding session keeps the IntEnum in
   the identity map, so the happy path stays exercised.

The important behavior — Pydantic accepting the new ``loss`` / ``grad_norm``
/ ``flops`` / ``worker_id`` fields and the router forwarding them to
``RunService.update_progress`` (which emits a ``STEP_COMPLETED`` ledger
event) — is what this test asserts.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import select

from distensor.cloud.api.routers.runs import update_progress as update_progress_handler
from distensor.cloud.api.schemas import RunProgressUpdate
from distensor.cloud.db.models import LedgerEvent, Run, RunStatus, User
from distensor.cloud.services.run import RunService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


class _FakeAuth:
    """Stand-in for ``AuthResult`` — only ``.user_id`` is read by the router."""

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id


def test_progress_schema_accepts_full_payload() -> None:
    """The new fields must be parsed through ``RunProgressUpdate`` intact."""
    body = RunProgressUpdate.model_validate(
        {
            "step": 3,
            "loss": 2.5,
            "grad_norm": 0.1,
            "flops": 1_000_000,
            "worker_id": None,
        }
    )
    assert body.step == 3
    assert body.loss == pytest.approx(2.5)
    assert body.grad_norm == pytest.approx(0.1)
    assert body.flops == 1_000_000
    assert body.worker_id is None


def test_progress_schema_ignores_unknown_field() -> None:
    """Pydantic v2 default ``extra='ignore'`` — unknown keys must not 422."""
    body = RunProgressUpdate.model_validate(
        {"step": 1, "wrong_field": 123, "loss": 0.5}
    )
    assert body.step == 1
    assert body.loss == pytest.approx(0.5)
    assert not hasattr(body, "wrong_field")


def test_progress_schema_rejects_negative_grad_norm() -> None:
    with pytest.raises(ValueError):
        RunProgressUpdate.model_validate({"step": 1, "grad_norm": -0.1})


def test_progress_schema_rejects_negative_flops() -> None:
    with pytest.raises(ValueError):
        RunProgressUpdate.model_validate({"step": 1, "flops": -1})


def test_progress_router_forwards_fields_and_emits_ledger_event(db_session: Session) -> None:
    """Route handler must pass loss/grad_norm/flops through to the service,
    which writes a STEP_COMPLETED ledger event with those fields."""
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="T")
    db_session.add(user)
    db_session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    db_session.add(run)
    db_session.flush()
    run_id = str(run.id)
    user_id = str(user.id)

    svc = RunService(db_session)
    auth = _FakeAuth(user_id=user_id)

    body = RunProgressUpdate(
        step=1, loss=2.0, grad_norm=0.1, flops=500_000_000, worker_id=None
    )

    response = asyncio.run(update_progress_handler(run_id, body, auth, svc))

    assert response.current_step == 1

    events = (
        db_session.execute(
            select(LedgerEvent).where(LedgerEvent.run_id == uuid.UUID(run_id))
        )
        .scalars()
        .all()
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.steps_completed == 1
    assert ev.flops == 500_000_000
    assert ev.metadata_["loss"] == pytest.approx(2.0)
    assert ev.metadata_["grad_norm"] == pytest.approx(0.1)


def test_progress_router_omits_optional_fields(db_session: Session) -> None:
    """Calling with only ``step`` (back-compat) still works; no loss/flops
    recorded."""
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="T")
    db_session.add(user)
    db_session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    db_session.add(run)
    db_session.flush()
    run_id = str(run.id)
    user_id = str(user.id)

    svc = RunService(db_session)
    auth = _FakeAuth(user_id=user_id)

    body = RunProgressUpdate(step=2)
    asyncio.run(update_progress_handler(run_id, body, auth, svc))

    ev = (
        db_session.execute(
            select(LedgerEvent).where(LedgerEvent.run_id == uuid.UUID(run_id))
        )
        .scalars()
        .one()
    )
    assert ev.steps_completed == 2
    assert ev.flops is None
    assert "loss" not in ev.metadata_
    assert "grad_norm" not in ev.metadata_
