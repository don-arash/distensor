"""Workers API router.

This router provides READ-ONLY access to worker state for provider dashboards.
Worker registration and heartbeats are handled exclusively by the Hub gRPC service
(distensor.hub.services.mesh.MeshService) to ensure a single source of truth.

The only write operation is DELETE for provider-initiated worker removal.
"""

from fastapi import APIRouter, HTTPException, Query, status

from distensor.cloud.api.deps import Redis, RequireProvider, WorkerRegistrySvc
from distensor.cloud.api.schemas import (
    WorkerHealthCheck,
    WorkerHealthResponse,
    WorkerListResponse,
    WorkerMetricsPoint,
    WorkerMetricsResponse,
    WorkerResponse,
)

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


@router.get("/{node_id}/metrics", response_model=WorkerMetricsResponse)
async def get_worker_metrics(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
    redis: Redis,
    since: float | None = Query(
        default=None,
        description="Unix timestamp; return only points strictly after this time.",
    ),
    limit: int = Query(
        default=120,
        ge=1,
        le=360,
        description="Maximum number of newest points to return (default: 120).",
    ),
) -> WorkerMetricsResponse:
    """Time-series metrics (memory, GPU/CPU utilization) for a worker.

    Backed by a Redis list capped at ~1 hour of history (10s heartbeat x 360
    points). Returns oldest-to-newest within the requested window. Provider
    must own the worker. Use ``since`` for incremental polling and ``limit``
    to bound payload size.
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
    if redis is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Metrics backend unavailable",
        )

    raw_points = redis.get_worker_metrics(node_id, since=since, limit=limit)
    points = [WorkerMetricsPoint(**p) for p in raw_points]
    return WorkerMetricsResponse(node_id=node_id, points=points)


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
