"""Tests for ``RollupService`` — issue #60.

Covers run-level rollup aggregation from ``ledger_events`` and worker-level
rollup aggregation from a fake Redis source. Verifies idempotency: running
the rollup twice on the same data produces identical rows.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import (
    LedgerEvent,
    LedgerEventType,
    MetricRollupDaily,
    Provider,
    Run,
    RunRollupDaily,
    RunStatus,
    User,
    Worker,
)
from distensor.cloud.services.rollup import RollupService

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


def _add_step(session: Session, run, worker, ts: datetime, *, loss: float, flops: int) -> None:
    session.add(
        LedgerEvent(
            run_id=run.id,
            worker_id=worker.id,
            event_type=LedgerEventType.STEP_COMPLETED,
            timestamp=ts,
            steps_completed=1,
            flops=flops,
            bytes_transferred=10,
            metadata_={"loss": loss},
        )
    )


class _FakeRedis:
    def __init__(self, points_by_node: dict[str, list[dict]]) -> None:
        self._points = points_by_node

    def get_worker_metrics(self, node_id: str, **_):
        return list(self._points.get(node_id, []))


def test_rollup_runs_aggregates_today(db_session: Session) -> None:
    _, _, worker, run = _seed(db_session)
    today = datetime.now(timezone.utc)
    _add_step(db_session, run, worker, today, loss=2.0, flops=100)
    _add_step(db_session, run, worker, today, loss=1.0, flops=200)
    db_session.flush()

    n = RollupService(db_session).rollup_runs(today.date())
    assert n == 1

    rollup = db_session.execute(
        select(RunRollupDaily).where(RunRollupDaily.run_id == run.id)
    ).scalar_one()
    assert rollup.steps == 2
    assert rollup.flops == 300
    assert rollup.avg_loss == 1.5
    assert rollup.active_workers == 1


def test_rollup_runs_is_idempotent(db_session: Session) -> None:
    _, _, worker, run = _seed(db_session)
    today = datetime.now(timezone.utc)
    _add_step(db_session, run, worker, today, loss=0.5, flops=50)
    db_session.flush()

    svc = RollupService(db_session)
    svc.rollup_runs(today.date())
    first = db_session.execute(
        select(RunRollupDaily.steps, RunRollupDaily.flops, RunRollupDaily.avg_loss).where(
            RunRollupDaily.run_id == run.id
        )
    ).one()

    svc.rollup_runs(today.date())
    second = db_session.execute(
        select(RunRollupDaily.steps, RunRollupDaily.flops, RunRollupDaily.avg_loss).where(
            RunRollupDaily.run_id == run.id
        )
    ).one()
    assert first == second


def test_rollup_runs_skips_other_days(db_session: Session) -> None:
    _, _, worker, run = _seed(db_session)
    today = datetime.now(timezone.utc)
    yesterday = today - timedelta(days=1)
    _add_step(db_session, run, worker, today, loss=1.0, flops=100)
    _add_step(db_session, run, worker, yesterday, loss=5.0, flops=999)
    db_session.flush()

    RollupService(db_session).rollup_runs(today.date())
    rollup = db_session.execute(
        select(RunRollupDaily).where(RunRollupDaily.run_id == run.id)
    ).scalar_one()
    assert rollup.steps == 1
    assert rollup.flops == 100
    assert rollup.avg_loss == 1.0


def test_rollup_workers_averages_redis_points(db_session: Session) -> None:
    _, _, worker, _ = _seed(db_session)
    today = datetime.now(timezone.utc)
    day_start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc).timestamp()

    redis = _FakeRedis(
        {
            worker.node_id: [
                {
                    "timestamp": day_start + 60,
                    "gpu_utilization": 0.4,
                    "memory_utilization": 0.5,
                    "memory_allocated_bytes": 1024,
                    "cpu_utilization": 0.2,
                },
                {
                    "timestamp": day_start + 120,
                    "gpu_utilization": 0.6,
                    "memory_utilization": 0.7,
                    "memory_allocated_bytes": 2048,
                    "cpu_utilization": 0.4,
                },
            ]
        }
    )

    n = RollupService(db_session).rollup_workers(today.date(), redis)
    assert n == 1

    rollup = db_session.execute(
        select(MetricRollupDaily).where(MetricRollupDaily.worker_id == worker.id)
    ).scalar_one()
    assert rollup.avg_gpu_util == 0.5
    assert rollup.avg_mem_util == 0.6
    assert rollup.avg_cpu_util == 0.30000000000000004 or round(rollup.avg_cpu_util, 3) == 0.3
    assert rollup.sample_count == 2
    assert rollup.uptime_seconds == 20


def test_rollup_workers_filters_other_days(db_session: Session) -> None:
    _, _, worker, _ = _seed(db_session)
    today = datetime.now(timezone.utc)
    day_start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc).timestamp()

    redis = _FakeRedis(
        {
            worker.node_id: [
                {
                    "timestamp": day_start + 60,
                    "gpu_utilization": 0.5,
                    "memory_utilization": 0.5,
                    "memory_allocated_bytes": 1,
                    "cpu_utilization": 0.5,
                },
                {  # yesterday
                    "timestamp": day_start - 3600,
                    "gpu_utilization": 0.99,
                    "memory_utilization": 0.99,
                    "memory_allocated_bytes": 1,
                    "cpu_utilization": 0.99,
                },
            ]
        }
    )

    RollupService(db_session).rollup_workers(today.date(), redis)
    rollup = db_session.execute(
        select(MetricRollupDaily).where(MetricRollupDaily.worker_id == worker.id)
    ).scalar_one()
    assert rollup.avg_gpu_util == 0.5
    assert rollup.sample_count == 1


def test_rollup_workers_idempotent(db_session: Session) -> None:
    _, _, worker, run = _seed(db_session)
    today = datetime.now(timezone.utc)
    day_start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc).timestamp()

    _add_step(db_session, run, worker, today, loss=1.0, flops=100)
    db_session.flush()

    redis = _FakeRedis(
        {
            worker.node_id: [
                {
                    "timestamp": day_start + 1,
                    "gpu_utilization": 0.3,
                    "memory_utilization": 0.4,
                    "memory_allocated_bytes": 1,
                    "cpu_utilization": 0.5,
                }
            ]
        }
    )

    svc = RollupService(db_session)
    svc.rollup_workers(today.date(), redis)
    first = db_session.execute(
        select(
            MetricRollupDaily.avg_gpu_util,
            MetricRollupDaily.steps_completed,
            MetricRollupDaily.flops,
            MetricRollupDaily.sample_count,
        ).where(MetricRollupDaily.worker_id == worker.id)
    ).one()

    svc.rollup_workers(today.date(), redis)
    second = db_session.execute(
        select(
            MetricRollupDaily.avg_gpu_util,
            MetricRollupDaily.steps_completed,
            MetricRollupDaily.flops,
            MetricRollupDaily.sample_count,
        ).where(MetricRollupDaily.worker_id == worker.id)
    ).one()
    assert first == second
