"""Provider-scoped usage aggregation from daily rollups.

Replaces the raw-event scan in ``AccountingService.get_provider_usage`` for
``GET /usage/provider``. Sums pre-aggregated rows from
``metric_rollups_daily`` for the provider's workers and counts distinct
runs from ``allocations`` over the period.

The previous implementation walked every ``ledger_events`` row in the
period; for any non-trivial deployment that scan dominated the request.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from distensor.cloud.db.models import Allocation, MetricRollupDaily, Worker

if TYPE_CHECKING:
    from datetime import date, datetime

    from sqlalchemy.orm import Session


def compute_provider_usage_from_rollups(
    session: Session,
    provider_id: str,
    start: date,
    end: date,
    period_start: datetime | None = None,
    period_end: datetime | None = None,
) -> dict:
    """Sum daily worker rollups for a provider over [start, end].

    Returns a dict matching the keyword args of ``ProviderUsageResponse``
    (excluding ``provider_id``). ``run_count`` is computed from the
    ``allocations`` table — distinct ``run_id`` for this provider's
    workers whose lease overlaps the period — using a correlated
    subquery so the worker list is not materialized in Python.

    ``period_start`` / ``period_end`` are optional precise instants used
    for the allocation overlap test. They default to midnight on
    ``start`` / ``end`` if not provided.
    """
    try:
        provider_uuid = uuid.UUID(provider_id)
    except ValueError:
        return _empty()

    provider_workers = select(Worker.id).where(Worker.provider_id == provider_uuid)

    rollup_stmt = select(
        func.coalesce(func.sum(MetricRollupDaily.uptime_seconds), 0),
        func.coalesce(func.sum(MetricRollupDaily.steps_completed), 0),
        func.coalesce(func.sum(MetricRollupDaily.bytes_transferred), 0),
        func.count(func.distinct(MetricRollupDaily.worker_id)),
        func.coalesce(func.sum(MetricRollupDaily.flops), 0),
    ).where(
        MetricRollupDaily.worker_id.in_(provider_workers),
        MetricRollupDaily.date >= start,
        MetricRollupDaily.date <= end,
    )
    row = session.execute(rollup_stmt).one()

    # Distinct runs that touched any of this provider's workers in the
    # window. Allocation overlap = created_at <= period_end AND
    # (released_at IS NULL OR released_at >= period_start).
    if period_end is None or period_start is None:
        from datetime import datetime as _dt
        from datetime import time as _time
        from datetime import timezone as _tz

        period_start = period_start or _dt.combine(start, _time.min, tzinfo=_tz.utc)
        period_end = period_end or _dt.combine(end, _time.max, tzinfo=_tz.utc)

    run_count_stmt = select(func.count(func.distinct(Allocation.run_id))).where(
        Allocation.worker_id.in_(provider_workers),
        Allocation.created_at <= period_end,
        (Allocation.released_at.is_(None)) | (Allocation.released_at >= period_start),
    )
    run_count = int(session.execute(run_count_stmt).scalar() or 0)

    return {
        "total_duration_seconds": float(row[0] or 0),
        "total_steps": int(row[1] or 0),
        "total_bytes_transferred": int(row[2] or 0),
        "run_count": run_count,
        "worker_count": int(row[3] or 0),
        "total_flops": int(row[4] or 0),
    }


def _empty() -> dict:
    return {
        "total_duration_seconds": 0.0,
        "total_steps": 0,
        "total_bytes_transferred": 0,
        "run_count": 0,
        "worker_count": 0,
        "total_flops": 0,
    }
