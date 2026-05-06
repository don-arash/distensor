"""Endpoint-level tests for ``GET /runs/{id}/history``.

We exercise the route handler directly (same approach as
``test_runs_progress.py`` — see that file for the rationale around
``TestClient`` and the SQLite identity-map pitfall).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import pytest

from distensor.cloud.api.routers.runs import get_run_history as get_run_history_handler
from distensor.cloud.db.models import Run, RunStatus, User
from distensor.cloud.services.run import RunService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


class _FakeAuth:
    def __init__(self, user_id: str) -> None:
        self.user_id = user_id


def _seed(db_session: Session) -> tuple[str, str]:
    user = User(email=f"t-{uuid.uuid4().hex[:8]}@example.com", name="T")
    db_session.add(user)
    db_session.flush()
    run = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    db_session.add(run)
    db_session.flush()
    return str(run.id), str(user.id)


def test_history_returns_seeded_points(db_session: Session) -> None:
    run_id, user_id = _seed(db_session)
    svc = RunService(db_session)
    svc.update_progress(run_id, step=1, loss=2.0, flops=100)
    svc.update_progress(run_id, step=2, loss=1.7, flops=100)
    svc.update_progress(run_id, step=3, loss=1.4, flops=100)

    auth = _FakeAuth(user_id=user_id)
    resp = asyncio.run(
        get_run_history_handler(run_id, auth, svc, from_step=None, to_step=None, max_points=2000)
    )

    assert resp.run_id == run_id
    assert [p.step for p in resp.points] == [1, 2, 3]
    assert resp.points[-1].loss == pytest.approx(1.4)
    assert resp.points[-1].flops_cumulative == 300
    assert resp.total == 3
    assert resp.downsampled is False


def test_history_404_for_other_user(db_session: Session) -> None:
    run_id, _ = _seed(db_session)
    other = User(email=f"o-{uuid.uuid4().hex[:8]}@example.com", name="O")
    db_session.add(other)
    db_session.flush()

    svc = RunService(db_session)
    svc.update_progress(run_id, step=1, loss=1.0)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            get_run_history_handler(
                run_id,
                _FakeAuth(str(other.id)),
                svc,
                from_step=None,
                to_step=None,
                max_points=2000,
            )
        )
    assert exc.value.status_code == 404


def test_history_marks_downsampled_for_long_runs(db_session: Session) -> None:
    run_id, user_id = _seed(db_session)
    svc = RunService(db_session)
    for i in range(1, 501):
        svc.update_progress(run_id, step=i, loss=1.0 / i)

    resp = asyncio.run(
        get_run_history_handler(
            run_id,
            _FakeAuth(user_id),
            svc,
            from_step=None,
            to_step=None,
            max_points=50,
        )
    )
    assert resp.total == 500
    assert resp.downsampled is True
    assert len(resp.points) <= 51
    assert resp.points[-1].step == 500
