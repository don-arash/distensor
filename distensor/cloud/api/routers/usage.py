"""Usage API router."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query, status

from distensor.cloud.api.deps import (
    AccountingSvc,
    DBSession,
    Redis,
    RequireProvider,
    RequireUser,
    RunSvc,
)
from distensor.cloud.api.schemas import (
    ProviderUsageResponse,
    UsageEventCreate,
    UsageSummaryResponse,
)
from distensor.cloud.services.accounting import UsageEvent
from distensor.cloud.services.provider_usage import compute_provider_usage_from_rollups

router = APIRouter()

PROVIDER_USAGE_CACHE_TTL = 60


@router.post("/events", status_code=status.HTTP_201_CREATED)
async def record_usage_event(
    body: UsageEventCreate,
    accounting_svc: AccountingSvc,
) -> dict:
    """Record a usage event."""
    event = UsageEvent(
        run_id=body.run_id,
        worker_id=body.worker_id,
        event_type=body.event_type,
        duration_seconds=body.duration_seconds,
        steps_completed=body.steps_completed,
        bytes_transferred=body.bytes_transferred,
        worker_signature=body.worker_signature,
        metadata=body.metadata,
    )
    event_id = accounting_svc.record_usage_event(event)
    return {"event_id": event_id}


@router.get("/run/{run_id}", response_model=UsageSummaryResponse)
async def get_run_usage(
    run_id: str,
    _auth: RequireUser,
    run_svc: RunSvc,
    accounting_svc: AccountingSvc,
) -> UsageSummaryResponse:
    """Get usage summary for a run."""
    # Verify run ownership
    run = run_svc.get_run(run_id, _auth.user_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    summary = accounting_svc.get_usage_summary(run_id)
    if not summary:
        return UsageSummaryResponse(
            run_id=run_id,
            total_duration_seconds=0.0,
            total_steps=0,
            total_bytes_transferred=0,
            worker_count=0,
            event_count=0,
            total_flops=0,
        )

    return UsageSummaryResponse(
        run_id=summary.run_id,
        total_duration_seconds=summary.total_duration_seconds,
        total_steps=summary.total_steps,
        total_bytes_transferred=summary.total_bytes_transferred,
        worker_count=summary.worker_count,
        event_count=summary.event_count,
        total_flops=summary.total_flops,
    )


@router.get("/provider", response_model=ProviderUsageResponse)
async def get_provider_usage(
    _auth: RequireProvider,
    db: DBSession,
    redis: Redis,
    start: datetime | None = Query(default=None),  # noqa: B008
    end: datetime | None = Query(default=None),  # noqa: B008
) -> ProviderUsageResponse:
    """Get usage summary for the current provider.

    Reads pre-aggregated daily rows from ``metric_rollups_daily`` and
    sums them server-side, then caches the result in Redis for
    ``PROVIDER_USAGE_CACHE_TTL`` seconds. The raw-event scan path
    (``AccountingService.get_provider_usage``) is no longer used here.
    """
    # Default to last 30 days
    if end is None:
        end = datetime.now(timezone.utc)
    if start is None:
        from datetime import timedelta

        start = end - timedelta(days=30)

    cache_key = (
        f"provider_usage:{_auth.provider_id}:{int(start.timestamp())}:{int(end.timestamp())}"
    )
    if redis is not None:
        cached = redis.get_cached_json(cache_key)
        if cached is not None:
            return ProviderUsageResponse(**cached)

    usage = compute_provider_usage_from_rollups(
        db,
        _auth.provider_id,
        start.date(),
        end.date(),
        period_start=start,
        period_end=end,
    )
    response = ProviderUsageResponse(provider_id=_auth.provider_id, **usage)

    if redis is not None:
        redis.set_cached_json(cache_key, response.model_dump(), ttl=PROVIDER_USAGE_CACHE_TTL)

    return response


@router.get("/run/{run_id}/events")
async def get_run_events(
    run_id: str,
    _auth: RequireUser,
    run_svc: RunSvc,
    accounting_svc: AccountingSvc,
    event_types: list[str] | None = Query(default=None),  # noqa: B008
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict:
    """Get usage events for a run."""
    # Verify run ownership
    run = run_svc.get_run(run_id, _auth.user_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    events = accounting_svc.get_run_events(run_id, event_types, limit)
    return {
        "run_id": run_id,
        "events": [
            {
                "id": str(e.id),
                "event_type": e.event_type.name,
                "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                "duration_seconds": e.duration_seconds,
                "steps_completed": e.steps_completed,
                "bytes_transferred": e.bytes_transferred,
                "trainer_acknowledged": e.trainer_acknowledged,
            }
            for e in events
        ],
        "total": len(events),
    }


@router.post("/events/{event_id}/acknowledge")
async def acknowledge_event(
    event_id: str,
    _auth: RequireUser,
    accounting_svc: AccountingSvc,
) -> dict:
    """Acknowledge a usage event (trainer confirms usage)."""
    success = accounting_svc.acknowledge_event(event_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Event not found",
        )
    return {"status": "acknowledged"}
