"""Endpoint-level tests for ``GET /workers/{id}/metrics?window=...``.

Drives the ``get_worker_metrics`` route handler directly (same approach
as ``test_runs_history.py``: avoids TestClient's thread/session issues
with the in-memory SQLite engine).
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pytest

from distensor.cloud.api.routers.workers import get_worker_metrics as get_metrics_handler
from distensor.cloud.config import CloudConfig
from distensor.cloud.db.models import MetricRollupDaily, Provider, Worker
from distensor.cloud.services.worker_registry import WorkerRegistryService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


class _FakeAuth:
    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id


def _seed(db_session: Session) -> tuple[str, str]:
    provider = Provider(email=f"p-{uuid.uuid4().hex[:8]}@example.com", name="P")
    db_session.add(provider)
    db_session.flush()
    worker = Worker(
        provider_id=provider.id,
        node_id=f"n-{uuid.uuid4().hex[:8]}",
        endpoint="localhost:50051",
    )
    db_session.add(worker)
    db_session.flush()
    return str(worker.id), str(provider.id), worker.node_id


def test_window_7d_returns_daily_rollup_points(db_session: Session) -> None:
    worker_id, provider_id, node_id = _seed(db_session)
    today = date.today()
    for i in range(7):
        db_session.add(
            MetricRollupDaily(
                worker_id=uuid.UUID(worker_id),
                date=today - timedelta(days=i),
                avg_gpu_util=0.1 * (i + 1),
                avg_cpu_util=0.05 * (i + 1),
                avg_mem_util=0.07 * (i + 1),
                uptime_seconds=3600,
                steps_completed=100,
                flops=1_000_000,
                bytes_transferred=1024,
                sample_count=360,
            )
        )
    db_session.flush()

    cfg = CloudConfig()
    svc = WorkerRegistryService(db_session, None, cfg.heartbeat_ttl_seconds)
    auth = _FakeAuth(provider_id)
    resp = asyncio.run(
        get_metrics_handler(
            node_id,
            auth,
            svc,
            redis=None,
            db=db_session,
            window="7d",
            since=None,
            limit=120,
        )
    )

    assert resp.granularity == "daily"
    assert 1 <= len(resp.points) <= 7
    # Newest day must be at the end (we order ascending by date).
    assert resp.points[-1].timestamp >= resp.points[0].timestamp


def test_window_1h_uses_redis_path(db_session: Session) -> None:
    """Default window=1h with no Redis must 503 — the handler should not
    try to fall back to rollups for the live mode."""
    _, provider_id, node_id = _seed(db_session)

    cfg = CloudConfig()
    svc = WorkerRegistryService(db_session, None, cfg.heartbeat_ttl_seconds)
    auth = _FakeAuth(provider_id)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            get_metrics_handler(
                node_id,
                auth,
                svc,
                redis=None,
                db=db_session,
                window="1h",
                since=None,
                limit=120,
            )
        )
    assert exc.value.status_code == 503


def test_other_provider_denied(db_session: Session) -> None:
    _, _, node_id = _seed(db_session)
    cfg = CloudConfig()
    svc = WorkerRegistryService(db_session, None, cfg.heartbeat_ttl_seconds)
    auth = _FakeAuth(str(uuid.uuid4()))

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            get_metrics_handler(
                node_id,
                auth,
                svc,
                redis=None,
                db=db_session,
                window="7d",
                since=None,
                limit=120,
            )
        )
    assert exc.value.status_code == 403
