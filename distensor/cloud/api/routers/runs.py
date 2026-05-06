"""Runs API router."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from distensor.cloud.api.deps import RequireUser, RunSvc, TelemetrySvc
from distensor.cloud.api.schemas import (
    RunCreate,
    RunHistoryPointResponse,
    RunHistoryResponse,
    RunListResponse,
    RunProgressUpdate,
    RunResponse,
    RunStatusUpdate,
)
from distensor.cloud.services.run import RunConfig, RunFilters

router = APIRouter()


@router.post("", response_model=RunResponse, status_code=status.HTTP_201_CREATED)
async def create_run(
    body: RunCreate,
    auth: RequireUser,
    run_svc: RunSvc,
) -> RunResponse:
    """Create a new training run."""
    config = RunConfig(
        total_steps=body.total_steps,
        parallel_config=body.parallel_config,
        storage=body.storage.model_dump() if body.storage else None,
        metadata=body.metadata,
    )
    run_info = run_svc.create_run(auth.user_id, config)
    return RunResponse(**run_info.__dict__)


@router.get("", response_model=RunListResponse)
async def list_runs(
    auth: RequireUser,
    run_svc: RunSvc,
    status_filter: Annotated[list[str] | None, Query(alias="status")] = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> RunListResponse:
    """List runs for the current user."""
    filters = RunFilters(
        statuses=status_filter,
        limit=limit,
        offset=offset,
    )
    runs = run_svc.list_runs(auth.user_id, filters)
    return RunListResponse(
        items=[RunResponse(**r.__dict__) for r in runs],
        total=len(runs),  # TODO: proper count query
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}", response_model=RunResponse)
async def get_run(
    run_id: str,
    auth: RequireUser,
    run_svc: RunSvc,
) -> RunResponse:
    """Get run details."""
    run_info = run_svc.get_run(run_id, auth.user_id)
    if not run_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )
    return RunResponse(**run_info.__dict__)


@router.patch("/{run_id}/progress", response_model=RunResponse)
async def update_progress(
    run_id: str,
    body: RunProgressUpdate,
    auth: RequireUser,
    run_svc: RunSvc,
) -> RunResponse:
    """Update run progress."""
    # Verify ownership
    run_info = run_svc.get_run(run_id, auth.user_id)
    if not run_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    run_svc.update_progress(
        run_id,
        body.step,
        body.checkpoint_uri,
        loss=body.loss,
        grad_norm=body.grad_norm,
        flops=body.flops,
        worker_id=body.worker_id,
    )

    # Get updated run
    run_info = run_svc.get_run(run_id, auth.user_id)
    return RunResponse(**run_info.__dict__)


@router.patch("/{run_id}/status", response_model=RunResponse)
async def update_status(
    run_id: str,
    body: RunStatusUpdate,
    auth: RequireUser,
    run_svc: RunSvc,
) -> RunResponse:
    """Update run status."""
    # Verify ownership
    run_info = run_svc.get_run(run_id, auth.user_id)
    if not run_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    success = run_svc.update_status(run_id, body.status, body.error_message)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid status: {body.status}",
        )

    run_info = run_svc.get_run(run_id, auth.user_id)
    return RunResponse(**run_info.__dict__)


@router.post("/{run_id}/cancel", response_model=RunResponse)
async def cancel_run(
    run_id: str,
    auth: RequireUser,
    run_svc: RunSvc,
) -> RunResponse:
    """Cancel a run."""
    success = run_svc.cancel_run(run_id, auth.user_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot cancel run (not found or already completed)",
        )

    run_info = run_svc.get_run(run_id, auth.user_id)
    return RunResponse(**run_info.__dict__)


@router.get("/{run_id}/history", response_model=RunHistoryResponse)
async def get_run_history(
    run_id: str,
    auth: RequireUser,
    run_svc: RunSvc,
    from_step: Annotated[int | None, Query(ge=0, alias="from")] = None,
    to_step: Annotated[int | None, Query(ge=0, alias="to")] = None,
    max_points: int = Query(default=2000, ge=1, le=10000),
) -> RunHistoryResponse:
    """Return per-step training history (loss, grad_norm, cumulative flops).

    Longer runs are downsampled server-side to ``max_points`` so clients
    can render a fixed resolution without buffering every event.
    """
    history = run_svc.get_history(
        run_id,
        auth.user_id,
        from_step=from_step,
        to_step=to_step,
        max_points=max_points,
    )
    if history is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )
    return RunHistoryResponse(
        run_id=run_id,
        points=[RunHistoryPointResponse(**p.__dict__) for p in history.points],
        total=history.total_events,
        downsampled=history.total_events > len(history.points),
    )


@router.get("/{run_id}/metrics")
async def get_run_metrics(
    run_id: str,
    auth: RequireUser,
    run_svc: RunSvc,
    telemetry_svc: TelemetrySvc,
) -> dict:
    """Get latest metrics for a run."""
    # Verify ownership
    run_info = run_svc.get_run(run_id, auth.user_id)
    if not run_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    metrics = telemetry_svc.get_latest_metrics(run_id)
    return {
        "run_id": run_id,
        "metrics": metrics,
    }


@router.get("/{run_id}/artifacts")
async def get_run_artifacts(
    run_id: str,
    auth: RequireUser,
    run_svc: RunSvc,
) -> dict:
    """Get artifacts for a run."""
    run_info = run_svc.get_run(run_id, auth.user_id)
    if not run_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    return {
        "run_id": run_id,
        "checkpoint_uri": run_info.checkpoint_uri,
        "logs_uri": run_info.logs_uri,
    }
