"""Workers API router.

This router provides READ-ONLY access to worker state for provider dashboards.
Worker registration and heartbeats are handled exclusively by the Hub gRPC service
(distensor.hub.services.mesh.MeshService) to ensure a single source of truth.

The only write operation is DELETE for provider-initiated worker removal.
"""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from distensor.cloud.api.deps import DBSession, Redis, RequireProvider, WorkerRegistrySvc
from distensor.cloud.api.schemas import (
    WorkerHealthCheck,
    WorkerHealthResponse,
    WorkerListResponse,
    WorkerMetricsPoint,
    WorkerMetricsResponse,
    WorkerResponse,
)
from distensor.cloud.db.models import MetricRollupDaily

router = APIRouter()


# NOTE: POST /workers (register) has been removed.
# Workers MUST register via Hub gRPC (MeshService.RegisterNode).
# This ensures version validation and prevents state divergence.

# NOTE: POST /{node_id}/heartbeat has been removed.
# Heartbeats MUST go through Hub gRPC (MeshService.HeartbeatNode).
# The Hub updates both in-memory state and PostgresNodeRegistry.


@router.get("", response_model=WorkerListResponse)
async def list_workers(
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> WorkerListResponse:
    """List workers for the current provider.

    Returns all workers registered by this provider, including their
    current status and liveness information.
    """
    workers = worker_svc.list_by_provider(auth.provider_id)
    return WorkerListResponse(
        items=[WorkerResponse(**w.__dict__) for w in workers],
        total=len(workers),
    )


@router.get("/{node_id}", response_model=WorkerResponse)
async def get_worker(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> WorkerResponse:
    """Get worker details.

    Returns detailed information about a specific worker, including
    its current status, capabilities, and liveness.
    """
    worker = worker_svc.get_worker(node_id)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )

    # Verify ownership
    if worker.provider_id != auth.provider_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    return WorkerResponse(**worker.__dict__)


@router.delete("/{node_id}")
async def remove_worker(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> dict:
    """Remove a worker from the provider's fleet.

    This is a provider-initiated removal (e.g., decommissioning a machine).
    It marks the worker as inactive in the database. The worker will need
    to re-register via Hub gRPC to become active again.

    Note: This is different from Hub's UnregisterNode which is called by
    the worker daemon itself during graceful shutdown.
    """
    # Verify ownership first
    worker = worker_svc.get_worker(node_id)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )

    if worker.provider_id != auth.provider_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    worker_svc.unregister_worker(node_id)
    return {"status": "removed", "node_id": node_id}


_WINDOW_DAYS = {"24h": 1, "7d": 7, "30d": 30}


@router.get("/{node_id}/metrics", response_model=WorkerMetricsResponse)
async def get_worker_metrics(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
    redis: Redis,
    db: DBSession,
    window: str = Query(
        default="1h",
        description=(
            "Window: '1h' (live Redis snapshot), '24h', '7d', or '30d' "
            "(daily rollup rows). Default: '1h'."
        ),
        pattern="^(1h|24h|7d|30d)$",
    ),
    since: float | None = Query(
        default=None,
        description="Live mode only. Unix timestamp; points with timestamp > since.",
    ),
    limit: int = Query(
        default=120,
        ge=1,
        le=360,
        description="Live mode only. Max newest points (default: 120).",
    ),
) -> WorkerMetricsResponse:
    """Time-series metrics (memory, GPU/CPU utilization) for a worker.

    ``window=1h`` reads from a Redis list of heartbeat-time snapshots
    (~360 points = 1h at 10s cadence). Longer windows (``24h|7d|30d``)
    read from ``metric_rollups_daily`` and return one point per day.

    Provider must own the worker.
    """
    worker = worker_svc.get_worker(node_id)
    if not worker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )
    if worker.provider_id != auth.provider_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )

    if window == "1h":
        if redis is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Metrics backend unavailable",
            )
        raw_points = redis.get_worker_metrics(node_id, since=since, limit=limit)
        points = [WorkerMetricsPoint(**p) for p in raw_points]
        return WorkerMetricsResponse(node_id=node_id, points=points, granularity="live")

    import uuid as _uuid

    days = _WINDOW_DAYS[window]
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).date()
    stmt = (
        select(MetricRollupDaily)
        .where(
            MetricRollupDaily.worker_id == _uuid.UUID(worker.id),
            MetricRollupDaily.date >= cutoff,
        )
        .order_by(MetricRollupDaily.date.asc())
    )
    rows = list(db.execute(stmt).scalars())
    points = [
        WorkerMetricsPoint(
            timestamp=datetime(
                r.date.year, r.date.month, r.date.day, tzinfo=timezone.utc
            ).timestamp(),
            gpu_utilization=r.avg_gpu_util,
            memory_utilization=r.avg_mem_util,
            memory_allocated_bytes=0,
            cpu_utilization=r.avg_cpu_util,
        )
        for r in rows
    ]
    return WorkerMetricsResponse(node_id=node_id, points=points, granularity="daily")


@router.get("/{node_id}/health", response_model=WorkerHealthResponse)
async def get_worker_health(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
    redis: Redis,
) -> WorkerHealthResponse:
    """Latest environment health snapshot for a worker.

    Backed by Redis (TTL 1h, refreshed on each heartbeat). Returns empty
    checks if no snapshot is stored. Provider must own the worker.
    """
    worker = worker_svc.get_worker(node_id)
    if not worker:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Worker not found")
    if worker.provider_id != auth.provider_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health backend unavailable",
        )
    snap = redis.get_worker_health(node_id)
    if snap is None:
        return WorkerHealthResponse(node_id=node_id, captured_at=0.0, checks=[])
    return WorkerHealthResponse(
        node_id=node_id,
        captured_at=float(snap.get("captured_at", 0.0)),
        checks=[WorkerHealthCheck(**c) for c in snap.get("checks", [])],
    )
