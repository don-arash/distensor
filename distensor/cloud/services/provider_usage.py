"""Provider-scoped usage aggregation from daily rollups.

Replaces the raw-event scan in ``AccountingService.get_provider_usage`` for
``GET /usage/provider``. Reads pre-aggregated rows from
``metric_rollups_daily`` for workers belonging to the provider, sums them,
and returns the totals shape that ``ProviderUsageResponse`` expects.

The previous implementation walked every ``ledger_events`` row in the
period; for any non-trivial deployment that scan dominated the request.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from distensor.cloud.db.models import MetricRollupDaily, Worker

if TYPE_CHECKING:
    from datetime import date

    from sqlalchemy.orm import Session


def compute_provider_usage_from_rollups(
    session: Session,
    provider_id: str,
    start: date,
    end: date,
) -> dict:
    """Sum daily worker rollups for a provider over [start, end].

    Returns a dict matching the keyword args of ``ProviderUsageResponse``
    (excluding ``provider_id``). ``run_count`` falls back to a distinct
    count of run_ids on ledger events touching this provider's workers
    is not stored in the metric rollup, so we approximate it as the
    count of distinct ``allocations.run_id`` for these workers in the
    window. For now we leave it at 0 and let the dashboard layer combine
    with ``/runs`` if it needs that figure — keeps the rollup query
    O(workers x days).
    """
    try:
        provider_uuid = uuid.UUID(provider_id)
    except ValueError:
        return _empty()

    worker_ids_stmt = select(Worker.id).where(Worker.provider_id == provider_uuid)
    worker_ids = list(session.execute(worker_ids_stmt).scalars())
    if not worker_ids:
        return _empty()

    stmt = select(
        func.coalesce(func.sum(MetricRollupDaily.uptime_seconds), 0),
        func.coalesce(func.sum(MetricRollupDaily.steps_completed), 0),
        func.coalesce(func.sum(MetricRollupDaily.bytes_transferred), 0),
        func.count(func.distinct(MetricRollupDaily.worker_id)),
        func.coalesce(func.sum(MetricRollupDaily.flops), 0),
    ).where(
        MetricRollupDaily.worker_id.in_(worker_ids),
        MetricRollupDaily.date >= start,
        MetricRollupDaily.date <= end,
    )
    row = session.execute(stmt).one()

    return {
        "total_duration_seconds": float(row[0] or 0),
        "total_steps": int(row[1] or 0),
        "total_bytes_transferred": int(row[2] or 0),
        "run_count": 0,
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
