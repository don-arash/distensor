"""Workers API router."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, status

from distensor.cloud.api.schemas import (
    WorkerListResponse,
    WorkerRegister,
    WorkerResponse,
)

if TYPE_CHECKING:
    from distensor.cloud.api.deps import RequireProvider, WorkerRegistrySvc

router = APIRouter()


@router.post("", response_model=WorkerResponse, status_code=status.HTTP_201_CREATED)
async def register_worker(
    body: WorkerRegister,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> WorkerResponse:
    """Register a new worker."""
    try:
        worker_svc.register_worker(
            provider_id=auth.provider_id,
            node_id=body.node_id,
            endpoint=body.endpoint,
            p2p_endpoint=body.p2p_endpoint,
            gpu_type=body.gpu_type,
            gpu_memory_gb=body.gpu_memory_gb,
            compute_backend=body.compute_backend,
            region=body.region,
            capabilities=body.capabilities,
            distensor_version=body.distensor_version,
            protocol_version=body.protocol_version,
        )
        # Get full info
        worker_info = worker_svc.get_worker(body.node_id)
        return WorkerResponse(**worker_info.__dict__)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@router.get("", response_model=WorkerListResponse)
async def list_workers(
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> WorkerListResponse:
    """List workers for the current provider."""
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
    """Get worker details."""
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


@router.post("/{node_id}/heartbeat")
async def heartbeat(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
    worker_status: str | None = None,
) -> dict:
    """Send worker heartbeat."""
    success = worker_svc.heartbeat(node_id, worker_status)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Worker not found",
        )
    return {"status": "ok"}


@router.delete("/{node_id}")
async def unregister_worker(
    node_id: str,
    auth: RequireProvider,
    worker_svc: WorkerRegistrySvc,
) -> dict:
    """Unregister a worker."""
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
    return {"status": "unregistered"}
