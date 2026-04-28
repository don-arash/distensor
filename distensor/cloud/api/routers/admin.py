"""Admin API router."""

import uuid

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from distensor.cloud.api.deps import (
    AccountingSvc,
    DBSession,
    Redis,
    RequireAdmin,
    WorkerRegistrySvc,
)
from distensor.cloud.api.schemas import (
    AdminWorkerListResponse,
    AdminWorkerResponse,
    CapacityBucket,
    CapacityResponse,
    ProviderListResponse,
    ProviderResponse,
    WorkerHealthCheck,
    WorkerHealthResponse,
)
from distensor.cloud.db.models import Provider, Worker

router = APIRouter()


def _summarize_health(snap: dict | None) -> str:
    """Reduce a health snapshot to ok | degraded | unhealthy | unknown."""
    if snap is None:
        return "unknown"
    checks = snap.get("checks") or []
    if not checks:
        return "unknown"
    failing = [c for c in checks if not c.get("ok", False)]
    if not failing:
        return "ok"
    if any(c.get("name") == "hub_reachable" for c in failing):
        return "unhealthy"
    return "degraded"


@router.get("/providers", response_model=ProviderListResponse)
async def list_providers(
    _auth: RequireAdmin,
    db: DBSession,
    active_only: bool = Query(default=True),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> ProviderListResponse:
    """List all providers (admin only)."""
    stmt = select(Provider)
    if active_only:
        stmt = stmt.where(Provider.is_active == True)  # noqa: E712
    stmt = stmt.offset(offset).limit(limit)

    providers = db.execute(stmt).scalars().all()

    # Get worker counts
    items = []
    for p in providers:
        worker_count = db.execute(
            select(func.count(Worker.id)).where(
                Worker.provider_id == p.id,
                Worker.is_active == True,  # noqa: E712
            )
        ).scalar()
        items.append(
            ProviderResponse(
                id=str(p.id),
                email=p.email,
                name=p.name,
                is_active=p.is_active,
                trust_score=p.trust_score,
                worker_count=worker_count or 0,
                created_at=p.created_at,
            )
        )

    total = db.execute(select(func.count(Provider.id))).scalar()
    return ProviderListResponse(items=items, total=total or 0)


@router.get("/workers", response_model=AdminWorkerListResponse)
async def list_all_workers(
    _auth: RequireAdmin,
    db: DBSession,
    redis: Redis,
    active_only: bool = Query(default=True),
    compute_backend: str | None = Query(default=None),
    region: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> AdminWorkerListResponse:
    """List all workers (admin only)."""
    stmt = select(Worker)
    if active_only:
        stmt = stmt.where(Worker.is_active == True)  # noqa: E712
    if compute_backend:
        stmt = stmt.where(Worker.compute_backend == compute_backend)
    if region:
        stmt = stmt.where(Worker.region == region)
    stmt = stmt.offset(offset).limit(limit)

    workers = db.execute(stmt).scalars().all()

    items = []
    for w in workers:
        provider = db.execute(
            select(Provider).where(Provider.id == w.provider_id)
        ).scalar_one_or_none()
        items.append(
            AdminWorkerResponse(
                id=str(w.id),
                node_id=w.node_id,
                provider_id=str(w.provider_id),
                provider_email=provider.email if provider else "unknown",
                endpoint=w.endpoint,
                gpu_type=w.gpu_type,
                compute_backend=w.compute_backend,
                region=w.region,
                status=w.status,
                trust_score=w.trust_score,
                distensor_version=w.distensor_version,
                is_active=w.is_active,
                created_at=w.created_at,
                health_summary=_summarize_health(
                    redis.get_worker_health(w.node_id) if redis else None
                ),
            )
        )

    total = db.execute(select(func.count(Worker.id))).scalar()
    return AdminWorkerListResponse(items=items, total=total or 0)


@router.get("/capacity", response_model=CapacityResponse)
async def get_capacity(
    _auth: RequireAdmin,
    db: DBSession,
) -> CapacityResponse:
    """Aggregate global compute capacity across all active workers.

    Reports total/available worker counts and memory, broken down by
    compute backend and region. ``available`` means the worker is active
    and idle (status='idle'). Aggregation is pushed to Postgres so this
    endpoint is O(groups) regardless of fleet size.
    """
    is_idle_count = func.count().filter(Worker.status == "idle")
    is_idle_mem = func.coalesce(
        func.sum(Worker.gpu_memory_gb).filter(Worker.status == "idle"),
        0.0,
    )
    total_mem_expr = func.coalesce(func.sum(Worker.gpu_memory_gb), 0.0)
    base = select(Worker.is_active == True).where(Worker.is_active == True)  # noqa: E712, F841

    totals_row = db.execute(
        select(
            func.count().label("total"),
            is_idle_count.label("available"),
            total_mem_expr.label("total_mem"),
            is_idle_mem.label("available_mem"),
        ).where(Worker.is_active == True)  # noqa: E712
    ).one()

    backend_rows = db.execute(
        select(
            func.coalesce(Worker.compute_backend, "unknown").label("key"),
            func.count().label("total"),
            is_idle_count.label("available"),
            total_mem_expr.label("total_mem"),
            is_idle_mem.label("available_mem"),
        )
        .where(Worker.is_active == True)  # noqa: E712
        .group_by(func.coalesce(Worker.compute_backend, "unknown"))
    ).all()

    region_rows = db.execute(
        select(
            func.coalesce(Worker.region, "unknown").label("key"),
            func.count().label("total"),
            is_idle_count.label("available"),
            total_mem_expr.label("total_mem"),
            is_idle_mem.label("available_mem"),
        )
        .where(Worker.is_active == True)  # noqa: E712
        .group_by(func.coalesce(Worker.region, "unknown"))
    ).all()

    def _bucket(row) -> CapacityBucket:
        return CapacityBucket(
            total=int(row.total or 0),
            available=int(row.available or 0),
            total_memory_gb=float(row.total_mem or 0.0),
            available_memory_gb=float(row.available_mem or 0.0),
        )

    return CapacityResponse(
        total_workers=int(totals_row.total or 0),
        available_workers=int(totals_row.available or 0),
        total_memory_gb=float(totals_row.total_mem or 0.0),
        available_memory_gb=float(totals_row.available_mem or 0.0),
        by_backend={r.key: _bucket(r) for r in backend_rows},
        by_region={r.key: _bucket(r) for r in region_rows},
    )


@router.get("/workers/{node_id}/health", response_model=WorkerHealthResponse)
async def admin_get_worker_health(
    node_id: str,
    auth: RequireAdmin,
    redis: Redis,
) -> WorkerHealthResponse:
    """Admin: latest health snapshot for any worker (no ownership check)."""
    del auth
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


@router.post("/workers/{node_id}/revoke")
async def revoke_worker(
    node_id: str,
    _auth: RequireAdmin,
    worker_svc: WorkerRegistrySvc,
) -> dict:
    """Revoke a worker identity (admin only)."""
    success = worker_svc.unregister_worker(node_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )
    return {"status": "revoked", "node_id": node_id}


@router.post("/providers/{provider_id}/suspend")
async def suspend_provider(
    provider_id: str,
    _auth: RequireAdmin,
    db: DBSession,
) -> dict:
    """Suspend a provider (admin only)."""
    try:
        provider_uuid = uuid.UUID(provider_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid provider ID",
        ) from None

    provider = db.execute(select(Provider).where(Provider.id == provider_uuid)).scalar_one_or_none()

    if not provider:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Provider not found",
        )

    provider.is_active = False

    # Also deactivate all workers
    workers = db.execute(select(Worker).where(Worker.provider_id == provider_uuid)).scalars().all()

    for w in workers:
        w.is_active = False

    db.flush()

    return {
        "status": "suspended",
        "provider_id": provider_id,
        "workers_deactivated": len(workers),
    }


@router.post("/providers/{provider_id}/activate")
async def activate_provider(
    provider_id: str,
    _auth: RequireAdmin,
    db: DBSession,
) -> dict:
    """Activate a provider (admin only)."""
    try:
        provider_uuid = uuid.UUID(provider_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid provider ID",
        ) from None

    provider = db.execute(select(Provider).where(Provider.id == provider_uuid)).scalar_one_or_none()

    if not provider:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Provider not found",
        )

    provider.is_active = True
    db.flush()

    return {"status": "activated", "provider_id": provider_id}


@router.get("/runs/{run_id}/audit")
async def export_audit_trail(
    run_id: str,
    _auth: RequireAdmin,
    accounting_svc: AccountingSvc,
) -> dict:
    """Export complete audit trail for a run (admin only)."""
    events = accounting_svc.export_audit_trail(run_id)
    return {
        "run_id": run_id,
        "events": events,
        "total": len(events),
    }


@router.post("/workers/{node_id}/trust-score")
async def update_trust_score(
    node_id: str,
    delta: float,
    _auth: RequireAdmin,
    worker_svc: WorkerRegistrySvc,
) -> dict:
    """Update worker trust score (admin only)."""
    new_score = worker_svc.update_trust_score(node_id, delta)
    if new_score is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )
    return {"node_id": node_id, "trust_score": new_score}
