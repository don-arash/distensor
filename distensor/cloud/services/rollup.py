"""Daily rollup service.

Folds high-cardinality time-series data — `ledger_events` and Redis worker
metric snapshots — into the small `run_rollups_daily` and
`metric_rollups_daily` tables. Endpoints that need long-window queries
read those tables directly instead of scanning raw events.

Idempotency: each `rollup_*` method computes the value for a (entity, date)
key from authoritative source data and overwrites the row. Re-running on
the same data produces identical rows.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from distensor.cloud.db.models import (
    LedgerEvent,
    LedgerEventType,
    MetricRollupDaily,
    RunRollupDaily,
    Worker,
)

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)

# Heartbeat interval used to estimate uptime from sample count. Matches the
# default in `RedisClient.store_worker_metrics`. If we change that interval
# the rollup will be off but only for the in-progress day.
HEARTBEAT_INTERVAL_SECONDS = 10


def _start_of_day(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def _end_of_day(d: date) -> datetime:
    return _start_of_day(d) + timedelta(days=1)


class RollupService:
    """Compute and persist daily rollups for runs and workers."""

    def __init__(self, session: Session) -> None:
        self._session = session

    # =========================================================================
    # Run rollups (from ledger_events)
    # =========================================================================

    def rollup_runs(self, target_date: date) -> int:
        """Recompute `run_rollups_daily` rows for `target_date`.

        Reads STEP_COMPLETED events whose timestamp falls on `target_date`
        (UTC), groups by run_id, and UPSERTs one row per run. Runs with
        no events that day are not touched (we do not write empty rows).

        Returns the number of rows upserted.
        """
        start = _start_of_day(target_date)
        end = _end_of_day(target_date)

        # SQL aggregates for fields that don't live inside JSON metadata.
        agg_stmt = (
            select(
                LedgerEvent.run_id,
                func.coalesce(func.sum(LedgerEvent.steps_completed), 0).label("steps"),
                func.coalesce(func.sum(LedgerEvent.flops), 0).label("flops"),
                func.count(func.distinct(LedgerEvent.worker_id)).label("active_workers"),
            )
            .where(
                LedgerEvent.event_type == LedgerEventType.STEP_COMPLETED,
                LedgerEvent.timestamp >= start,
                LedgerEvent.timestamp < end,
            )
            .group_by(LedgerEvent.run_id)
        )
        agg_rows = self._session.execute(agg_stmt).all()

        # avg_loss requires reaching into metadata['loss']. JSON path
        # extraction differs across Postgres/SQLite enough that the
        # cleanest portable approach is to load the loss values for runs
        # that had STEP_COMPLETED events today and average them in
        # Python. One STEP_COMPLETED row per training step is small —
        # even at 1000 steps/sec a day is ~86M rows per run, which would
        # already be fanned out across many runs.
        loss_stmt = select(LedgerEvent.run_id, LedgerEvent.metadata_).where(
            LedgerEvent.event_type == LedgerEventType.STEP_COMPLETED,
            LedgerEvent.timestamp >= start,
            LedgerEvent.timestamp < end,
        )
        loss_by_run: dict[uuid.UUID, list[float]] = {}
        for run_id, metadata in self._session.execute(loss_stmt).all():
            if not metadata:
                continue
            loss = metadata.get("loss")
            if loss is None:
                continue
            try:
                loss_by_run.setdefault(run_id, []).append(float(loss))
            except (TypeError, ValueError):
                continue

        upserted = 0
        for run_id, steps, flops_sum, active_workers in agg_rows:
            losses = loss_by_run.get(run_id, [])
            avg_loss = sum(losses) / len(losses) if losses else None
            self._upsert(
                RunRollupDaily,
                {"run_id": run_id, "date": target_date},
                {
                    "steps": int(steps or 0),
                    "flops": int(flops_sum or 0),
                    "avg_loss": avg_loss,
                    "active_workers": int(active_workers or 0),
                },
            )
            upserted += 1

        self._session.flush()
        return upserted

    # =========================================================================
    # Worker rollups (from Redis metrics list + ledger_events)
    # =========================================================================

    def rollup_workers(self, target_date: date, redis: RedisClient | None) -> int:
        """Recompute `metric_rollups_daily` rows for `target_date`.

        For each worker:
        - Pull its Redis metrics list, filter to points whose timestamp falls
          on `target_date`, average gpu/cpu/mem util, and estimate uptime
          as ``sample_count * HEARTBEAT_INTERVAL_SECONDS``.
        - Sum steps/flops/bytes from `ledger_events` scoped to this worker
          on this date.
        - UPSERT.

        Workers with no Redis points and no ledger activity that day are
        skipped (no empty rows).

        Returns number of rows upserted.
        """
        # All workers — we don't know which had activity in Redis without
        # asking, and the ledger-only path would miss util-only days.
        worker_ids = list(self._session.execute(select(Worker.id, Worker.node_id)).all())

        # Pre-aggregate ledger events for this day, grouped by worker.
        start = _start_of_day(target_date)
        end = _end_of_day(target_date)
        ledger_stmt = (
            select(
                LedgerEvent.worker_id,
                func.coalesce(func.sum(LedgerEvent.steps_completed), 0).label("steps"),
                func.coalesce(func.sum(LedgerEvent.flops), 0).label("flops"),
                func.coalesce(func.sum(LedgerEvent.bytes_transferred), 0).label("bytes"),
            )
            .where(
                LedgerEvent.timestamp >= start,
                LedgerEvent.timestamp < end,
                LedgerEvent.worker_id.is_not(None),
            )
            .group_by(LedgerEvent.worker_id)
        )
        ledger_by_worker: dict[uuid.UUID, tuple[int, int, int]] = {
            wid: (int(steps), int(flops_sum), int(bytes_))
            for wid, steps, flops_sum, bytes_ in self._session.execute(ledger_stmt).all()
        }

        day_start_ts = start.timestamp()
        day_end_ts = end.timestamp()

        upserted = 0
        for worker_uuid, node_id in worker_ids:
            gpu_sum = cpu_sum = mem_sum = 0.0
            samples = 0
            if redis is not None:
                points = redis.get_worker_metrics(node_id)
                for p in points:
                    ts = float(p.get("timestamp", 0))
                    if ts < day_start_ts or ts >= day_end_ts:
                        continue
                    gpu_sum += float(p.get("gpu_utilization", 0.0))
                    cpu_sum += float(p.get("cpu_utilization", 0.0))
                    mem_sum += float(p.get("memory_utilization", 0.0))
                    samples += 1

            ledger = ledger_by_worker.get(worker_uuid, (0, 0, 0))
            steps, flops_sum, bytes_transferred = ledger

            if samples == 0 and steps == 0 and flops_sum == 0 and bytes_transferred == 0:
                continue

            self._upsert(
                MetricRollupDaily,
                {"worker_id": worker_uuid, "date": target_date},
                {
                    "avg_gpu_util": (gpu_sum / samples) if samples else 0.0,
                    "avg_cpu_util": (cpu_sum / samples) if samples else 0.0,
                    "avg_mem_util": (mem_sum / samples) if samples else 0.0,
                    "uptime_seconds": samples * HEARTBEAT_INTERVAL_SECONDS,
                    "steps_completed": steps,
                    "flops": flops_sum,
                    "bytes_transferred": bytes_transferred,
                    "sample_count": samples,
                },
            )
            upserted += 1

        self._session.flush()
        return upserted

    # =========================================================================
    # Periodic tick
    # =========================================================================

    def run_periodic(self, redis: RedisClient | None) -> dict[str, int]:
        """Recompute today's rollups, plus yesterday's during the first hour
        after midnight UTC (so a final, complete row lands once the day rolls
        over).
        """
        now = datetime.now(timezone.utc)
        today = now.date()
        result = {
            "runs_today": self.rollup_runs(today),
            "workers_today": self.rollup_workers(today, redis),
        }
        if now.hour == 0:
            yesterday = today - timedelta(days=1)
            result["runs_yesterday"] = self.rollup_runs(yesterday)
            result["workers_yesterday"] = self.rollup_workers(yesterday, redis)
        return result

    # =========================================================================
    # Helpers
    # =========================================================================

    def _upsert(self, model, key: dict, values: dict) -> None:
        """Dialect-aware UPSERT replacing all non-key columns."""
        bind = self._session.get_bind()
        dialect = bind.dialect.name if bind is not None else ""
        row = {**key, **values}
        if dialect == "postgresql":
            stmt = pg_insert(model).values(**row)
            stmt = stmt.on_conflict_do_update(
                index_elements=list(key.keys()),
                set_=values,
            )
        elif dialect == "sqlite":
            stmt = sqlite_insert(model).values(**row)
            stmt = stmt.on_conflict_do_update(
                index_elements=list(key.keys()),
                set_=values,
            )
        else:  # generic fallback: delete-then-insert
            self._session.query(model).filter_by(**key).delete()
            self._session.add(model(**row))
            return
        self._session.execute(stmt)
