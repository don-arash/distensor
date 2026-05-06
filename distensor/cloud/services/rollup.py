"""Daily rollup service.

Folds high-cardinality time-series data — `ledger_events` and Redis worker
metric snapshots — into the small `run_rollups_daily` and
`metric_rollups_daily` tables. Endpoints that need long-window queries
read those tables directly instead of scanning raw events.

Two distinct idempotency strategies, picked by source durability:

- Run rollups read STEP_COMPLETED events from `ledger_events`, which is
  append-only and durable. Each tick UPSERT-replaces the row from the
  full-day aggregate; recomputing is a no-op.

- Worker rollups blend two sources: `ledger_events` (durable — replace
  each tick) and the Redis worker-metrics list (volatile — capped at
  ~1 hour of history). For util fields we cannot replace from the
  current Redis snapshot without losing the rest of the day, so we
  accumulate using the row's ``last_metric_ts`` high-water mark: only
  points with ``timestamp > last_metric_ts`` and within the target day
  contribute. This is still idempotent (re-running with the same Redis
  contents folds in zero new points).
"""

from __future__ import annotations

import contextlib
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

# Workers that haven't heartbeated in this long are skipped by the worker
# rollup — they have no live Redis metrics to fold in and any ledger
# activity already gets covered when they come back online.
WORKER_ACTIVE_LOOKBACK = timedelta(hours=24)


def _start_of_day(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def _end_of_day(d: date) -> datetime:
    return _start_of_day(d) + timedelta(days=1)


class RollupService:
    """Compute and persist daily rollups for runs and workers."""

    def __init__(self, session: Session) -> None:
        self._session = session

    # =========================================================================
    # Run rollups (from ledger_events — durable, UPSERT-replace)
    # =========================================================================

    def rollup_runs(self, target_date: date) -> int:
        """Recompute `run_rollups_daily` rows for `target_date`.

        Reads STEP_COMPLETED events whose timestamp falls on `target_date`
        (UTC) in a single scan, groups by run_id in Python (to extract
        ``metadata.loss`` portably across Postgres JSONB and SQLite JSON
        without dialect-specific path expressions), and UPSERTs one row
        per run. Runs with no events that day are not touched.

        Returns the number of rows upserted.
        """
        start = _start_of_day(target_date)
        end = _end_of_day(target_date)

        stmt = select(
            LedgerEvent.run_id,
            LedgerEvent.worker_id,
            LedgerEvent.steps_completed,
            LedgerEvent.flops,
            LedgerEvent.metadata_,
        ).where(
            LedgerEvent.event_type == LedgerEventType.STEP_COMPLETED,
            LedgerEvent.timestamp >= start,
            LedgerEvent.timestamp < end,
        )

        accum: dict[uuid.UUID, dict] = {}
        for run_id, worker_id, steps_completed, flops, metadata in self._session.execute(
            stmt
        ).all():
            slot = accum.setdefault(
                run_id,
                {"steps": 0, "flops": 0, "losses": [], "workers": set()},
            )
            slot["steps"] += int(steps_completed or 0)
            slot["flops"] += int(flops or 0)
            if worker_id is not None:
                slot["workers"].add(worker_id)
            if metadata:
                loss = metadata.get("loss")
                if loss is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        slot["losses"].append(float(loss))

        upserted = 0
        for run_id, slot in accum.items():
            losses = slot["losses"]
            avg_loss = sum(losses) / len(losses) if losses else None
            self._upsert(
                RunRollupDaily,
                {"run_id": run_id, "date": target_date},
                {
                    "steps": slot["steps"],
                    "flops": slot["flops"],
                    "avg_loss": avg_loss,
                    "active_workers": len(slot["workers"]),
                },
            )
            upserted += 1

        self._session.flush()
        return upserted

    # =========================================================================
    # Worker rollups (Redis util — accumulated; ledger fields — replaced)
    # =========================================================================

    def rollup_workers(self, target_date: date, redis: RedisClient | None) -> int:
        """Recompute `metric_rollups_daily` rows for `target_date`.

        For each active worker (heartbeated within the last 24h):

        - **Ledger fields** (``steps_completed``, ``flops``,
          ``bytes_transferred``) are recomputed from the full day's
          `ledger_events` and replace the existing row's values.
        - **Util fields** (``avg_gpu_util``, ``avg_cpu_util``,
          ``avg_mem_util``, ``sample_count``, ``uptime_seconds``)
          accumulate: only Redis points with
          ``timestamp > existing.last_metric_ts`` and within the target
          day are folded into the row, then the new ``last_metric_ts``
          becomes the maximum timestamp seen. This is what lets a daily
          row reflect the whole day even though Redis only retains ~1h.

        Workers with no activity (no ledger events and no new Redis
        points and no existing row) are skipped.

        Returns number of rows upserted.
        """
        start = _start_of_day(target_date)
        end = _end_of_day(target_date)
        day_start_ts = start.timestamp()
        day_end_ts = end.timestamp()
        active_cutoff = datetime.now(timezone.utc) - WORKER_ACTIVE_LOOKBACK

        # Active workers only — no point hammering Redis for nodes that
        # haven't checked in.
        worker_rows = list(
            self._session.execute(
                select(Worker.id, Worker.node_id).where(
                    (Worker.last_heartbeat.is_not(None)) & (Worker.last_heartbeat >= active_cutoff)
                )
            ).all()
        )

        # Pre-aggregate ledger events for this day, grouped by worker.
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

        # Existing rollup rows for this date — needed to accumulate the
        # util fields and to know each worker's last_metric_ts. We
        # expire any cached ORM instances first so a second tick within
        # the same session sees the values written by the prior tick's
        # UPSERT (which goes through Core, not the ORM identity map).
        self._session.expire_all()
        existing_stmt = select(
            MetricRollupDaily.worker_id,
            MetricRollupDaily.sample_count,
            MetricRollupDaily.avg_gpu_util,
            MetricRollupDaily.avg_cpu_util,
            MetricRollupDaily.avg_mem_util,
            MetricRollupDaily.last_metric_ts,
        ).where(MetricRollupDaily.date == target_date)
        existing: dict[uuid.UUID, tuple[int, float, float, float, float]] = {
            row[0]: (row[1], row[2], row[3], row[4], row[5])
            for row in self._session.execute(existing_stmt).all()
        }

        upserted = 0
        for worker_uuid, node_id in worker_rows:
            existing_row = existing.get(worker_uuid)
            if existing_row is not None:
                old_count, old_gpu_avg, old_cpu_avg, old_mem_avg, last_seen = existing_row
                old_gpu_sum = old_gpu_avg * old_count
                old_cpu_sum = old_cpu_avg * old_count
                old_mem_sum = old_mem_avg * old_count
            else:
                old_count = 0
                old_gpu_sum = old_cpu_sum = old_mem_sum = 0.0
                last_seen = 0.0

            new_gpu_sum = new_cpu_sum = new_mem_sum = 0.0
            new_samples = 0
            max_ts = last_seen

            if redis is not None:
                points = redis.get_worker_metrics(node_id)
                for p in points:
                    ts = float(p.get("timestamp", 0))
                    if ts <= last_seen or ts < day_start_ts or ts >= day_end_ts:
                        continue
                    new_gpu_sum += float(p.get("gpu_utilization", 0.0))
                    new_cpu_sum += float(p.get("cpu_utilization", 0.0))
                    new_mem_sum += float(p.get("memory_utilization", 0.0))
                    new_samples += 1
                    if ts > max_ts:
                        max_ts = ts

            ledger = ledger_by_worker.get(worker_uuid, (0, 0, 0))
            steps, flops_sum, bytes_transferred = ledger

            if (
                existing_row is None
                and new_samples == 0
                and steps == 0
                and flops_sum == 0
                and bytes_transferred == 0
            ):
                continue

            total_count = old_count + new_samples
            avg_gpu = (old_gpu_sum + new_gpu_sum) / total_count if total_count else 0.0
            avg_cpu = (old_cpu_sum + new_cpu_sum) / total_count if total_count else 0.0
            avg_mem = (old_mem_sum + new_mem_sum) / total_count if total_count else 0.0

            self._upsert(
                MetricRollupDaily,
                {"worker_id": worker_uuid, "date": target_date},
                {
                    "avg_gpu_util": avg_gpu,
                    "avg_cpu_util": avg_cpu,
                    "avg_mem_util": avg_mem,
                    "uptime_seconds": total_count * HEARTBEAT_INTERVAL_SECONDS,
                    "steps_completed": steps,
                    "flops": flops_sum,
                    "bytes_transferred": bytes_transferred,
                    "sample_count": total_count,
                    "last_metric_ts": max_ts,
                },
            )
            upserted += 1

        self._session.flush()
        return upserted

    # =========================================================================
    # Periodic tick
    # =========================================================================

    def run_periodic(self, redis: RedisClient | None) -> dict[str, int]:
        """Recompute today's rollups, plus yesterday's run rollup on every
        tick.

        Yesterday's run rollup is cheap to recompute from `ledger_events`
        (durable) and runs unconditionally so that a missed tick around
        midnight does not leave yesterday under-counted. Yesterday's
        worker rollup is also called: ledger fields are still durable;
        util fields will see no new Redis points (Redis no longer has
        yesterday's data) and the existing row is preserved.
        """
        now = datetime.now(timezone.utc)
        today = now.date()
        yesterday = today - timedelta(days=1)
        return {
            "runs_today": self.rollup_runs(today),
            "workers_today": self.rollup_workers(today, redis),
            "runs_yesterday": self.rollup_runs(yesterday),
            "workers_yesterday": self.rollup_workers(yesterday, redis),
        }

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
