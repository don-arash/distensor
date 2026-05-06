"""Endpoint-level tests for ``GET /usage/provider`` (rollup-backed)."""

from __future__ import annotations

import asyncio
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from distensor.cloud.api.routers.usage import get_provider_usage as get_usage_handler
from distensor.cloud.db.models import (
    Allocation,
    AllocationStatus,
    MetricRollupDaily,
    Provider,
    Run,
    RunStatus,
    User,
    Worker,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


class _FakeAuth:
    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id


class _StubRedisCache:
    """Minimal in-memory stand-in exposing only the cache methods used."""

    def __init__(self) -> None:
        self.store: dict = {}

    def get_cached_json(self, key: str):
        return self.store.get(key)

    def set_cached_json(self, key: str, value: dict, ttl: int = 60) -> None:  # noqa: ARG002
        self.store[key] = value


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
    today = date.today()
    for i in range(3):
        db_session.add(
            MetricRollupDaily(
                worker_id=worker.id,
                date=today - timedelta(days=i),
                avg_gpu_util=0.5,
                avg_cpu_util=0.5,
                avg_mem_util=0.5,
                uptime_seconds=3600,
                steps_completed=100,
                flops=1_000_000,
                bytes_transferred=1024,
                sample_count=360,
            )
        )
    db_session.flush()
    return str(provider.id), str(worker.id)


def test_provider_usage_sums_rollups(db_session: Session) -> None:
    provider_id, _ = _seed(db_session)
    auth = _FakeAuth(provider_id)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=30)

    resp = asyncio.run(get_usage_handler(auth, db_session, redis=None, start=start, end=end))
    assert resp.provider_id == provider_id
    assert resp.total_duration_seconds == 3 * 3600
    assert resp.total_steps == 300
    assert resp.total_flops == 3_000_000
    assert resp.total_bytes_transferred == 3 * 1024
    assert resp.worker_count == 1


def test_provider_usage_run_count_from_allocations(db_session: Session) -> None:
    provider_id, worker_id = _seed(db_session)
    user = User(email=f"u-{uuid.uuid4().hex[:8]}@example.com", name="U")
    db_session.add(user)
    db_session.flush()
    run_a = Run(user_id=user.id, status=RunStatus.RUNNING, total_steps=100)
    run_b = Run(user_id=user.id, status=RunStatus.COMPLETED, total_steps=50)
    db_session.add_all([run_a, run_b])
    db_session.flush()
    now = datetime.now(timezone.utc)
    db_session.add_all(
        [
            Allocation(
                run_id=run_a.id,
                worker_id=uuid.UUID(worker_id),
                status=AllocationStatus.ACTIVE,
                lease_expires_at=now + timedelta(hours=1),
            ),
            Allocation(
                run_id=run_b.id,
                worker_id=uuid.UUID(worker_id),
                status=AllocationStatus.RELEASED,
                lease_expires_at=now,
                released_at=now - timedelta(hours=2),
            ),
        ]
    )
    db_session.flush()

    auth = _FakeAuth(provider_id)
    end = now
    start = end - timedelta(days=30)

    resp = asyncio.run(get_usage_handler(auth, db_session, redis=None, start=start, end=end))
    assert resp.run_count == 2


def test_provider_usage_cache_short_circuits_db(db_session: Session) -> None:
    provider_id, _worker_id = _seed(db_session)
    auth = _FakeAuth(provider_id)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=30)
    redis = _StubRedisCache()

    first = asyncio.run(get_usage_handler(auth, db_session, redis=redis, start=start, end=end))

    # Mutate DB after first call: drop all rollups. Cached path should
    # still return the original totals.
    db_session.query(MetricRollupDaily).delete()
    db_session.flush()

    second = asyncio.run(get_usage_handler(auth, db_session, redis=redis, start=start, end=end))
    assert second.total_steps == first.total_steps
    assert second.total_flops == first.total_flops
