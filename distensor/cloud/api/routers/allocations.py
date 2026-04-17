"""Allocations API router."""

from fastapi import APIRouter, HTTPException, status

from distensor.cloud.api.deps import AllocationSvc, RequireUser, RunSvc
from distensor.cloud.api.schemas import (
    AllocationListResponse,
    AllocationRequest,
    AllocationResponse,
)
from distensor.cloud.services.allocation import AllocationConstraints
from distensor.core.exceptions import InvalidTopologyError

router = APIRouter()


@router.post("", response_model=AllocationListResponse, status_code=status.HTTP_201_CREATED)
async def request_allocation(
    body: AllocationRequest,
    _auth: RequireUser,
    run_svc: RunSvc,
    allocation_svc: AllocationSvc,
) -> AllocationListResponse:
    """Request worker allocation for a run."""
    # Verify run ownership
    run = run_svc.get_run(body.run_id, _auth.user_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    try:
        constraints = AllocationConstraints(
            compute_backends=body.compute_backends,
            min_gpu_memory_gb=body.min_gpu_memory_gb,
            regions=body.regions,
            min_trust_score=body.min_trust_score,
            worker_count=body.worker_count,
            data_parallel=body.data_parallel,
            tensor_parallel=body.tensor_parallel,
            pipeline_parallel=body.pipeline_parallel,
            lease_duration_seconds=body.lease_duration_seconds,
        )
        allocations = allocation_svc.request_allocation(body.run_id, constraints)
        return AllocationListResponse(
            items=[AllocationResponse(**a.__dict__) for a in allocations],
            total=len(allocations),
        )
    except (ValueError, InvalidTopologyError) as e:
        raise HTTPException(  # noqa: B904
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@router.get("/run/{run_id}", response_model=AllocationListResponse)
async def get_run_allocations(
    run_id: str,
    _auth: RequireUser,
    run_svc: RunSvc,
    allocation_svc: AllocationSvc,
) -> AllocationListResponse:
    """Get allocations for a run."""
    # Verify run ownership
    run = run_svc.get_run(run_id, _auth.user_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    allocations = allocation_svc.get_run_allocations(run_id)
    return AllocationListResponse(
        items=[AllocationResponse(**a.__dict__) for a in allocations],
        total=len(allocations),
    )


@router.post("/{allocation_id}/claim")
async def claim_allocation(
    allocation_id: str,
    worker_id: str,
    allocation_svc: AllocationSvc,
) -> dict:
    """Claim an allocation (called by worker)."""
    success = allocation_svc.claim_allocation(allocation_id, worker_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot claim allocation",
        )
    return {"status": "claimed"}


@router.post("/{allocation_id}/activate")
async def activate_allocation(
    allocation_id: str,
    allocation_svc: AllocationSvc,
) -> dict:
    """Activate an allocation (worker started working)."""
    success = allocation_svc.activate_allocation(allocation_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot activate allocation",
        )
    return {"status": "active"}


@router.post("/{allocation_id}/release")
async def release_allocation(
    allocation_id: str,
    _auth: RequireUser,
    allocation_svc: AllocationSvc,
) -> dict:
    """Release an allocation."""
    success = allocation_svc.release_allocation(allocation_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Allocation not found",
        )
    return {"status": "released"}


@router.post("/{allocation_id}/extend")
async def extend_lease(
    allocation_id: str,
    duration_seconds: int,
    _auth: RequireUser,
    allocation_svc: AllocationSvc,
) -> dict:
    """Extend allocation lease."""
    success = allocation_svc.extend_lease(allocation_id, duration_seconds)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot extend lease",
        )
    return {"status": "extended", "duration_seconds": duration_seconds}


@router.post("/run/{run_id}/release-all")
async def release_run_allocations(
    run_id: str,
    _auth: RequireUser,
    run_svc: RunSvc,
    allocation_svc: AllocationSvc,
) -> dict:
    """Release all allocations for a run."""
    # Verify run ownership
    run = run_svc.get_run(run_id, _auth.user_id)
    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found",
        )

    count = allocation_svc.release_run_allocations(run_id)
    return {"status": "released", "count": count}
