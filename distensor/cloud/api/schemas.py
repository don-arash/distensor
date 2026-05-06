"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from datetime import datetime

# ============================================================================
# Common
# ============================================================================


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str
    code: str | None = None


class PaginatedResponse(BaseModel):
    """Paginated list response."""

    items: list
    total: int
    limit: int
    offset: int


# ============================================================================
# Runs
# ============================================================================


class StorageConfig(BaseModel):
    """User-provided S3-compatible storage credentials.

    Users bring their own bucket (Cloudflare R2, AWS S3, etc.).
    Credentials are stored encrypted in run_config and never logged.
    """

    endpoint_url: str = Field(
        ..., description="S3-compatible endpoint (e.g. https://acct.r2.cloudflarestorage.com)"
    )
    access_key_id: str
    secret_access_key: str
    bucket: str
    prefix: str = Field(default="", description="Key prefix within the bucket")
    region: str = Field(default="auto", description="Bucket region (use 'auto' for R2)")


class RunCreate(BaseModel):
    """Request to create a run."""

    total_steps: int = Field(default=0, ge=0)
    parallel_config: dict | None = None
    storage: StorageConfig | None = Field(
        default=None,
        description="S3-compatible storage for checkpoints and logs. "
        "If omitted, checkpoints are not persisted to object storage.",
    )
    metadata: dict | None = None


class RunResponse(BaseModel):
    """Run information."""

    id: str
    user_id: str
    status: str
    current_step: int
    total_steps: int
    progress: float
    error_message: str
    checkpoint_uri: str | None
    logs_uri: str | None
    parallel_config: dict
    created_at: float
    started_at: float | None
    completed_at: float | None
    metadata: dict


class RunProgressUpdate(BaseModel):
    """Request to update run progress."""

    step: int = Field(ge=0)
    checkpoint_uri: str | None = None
    loss: float | None = None
    grad_norm: float | None = Field(default=None, ge=0.0)
    flops: int | None = Field(default=None, ge=0)
    worker_id: str | None = None


class RunStatusUpdate(BaseModel):
    """Request to update run status."""

    status: str
    error_message: str = ""


class RunListResponse(BaseModel):
    """List of runs."""

    items: list[RunResponse]
    total: int
    limit: int
    offset: int


class RunHistoryPointResponse(BaseModel):
    """One point on a run's per-step training history."""

    step: int
    loss: float | None
    grad_norm: float | None
    flops_cumulative: int
    timestamp: float


class RunHistoryResponse(BaseModel):
    """Per-step training history for a run."""

    run_id: str
    points: list[RunHistoryPointResponse]
    total: int
    downsampled: bool


# ============================================================================
# Workers
# ============================================================================


class WorkerRegister(BaseModel):
    """Request to register a worker.

    DEPRECATED: Workers should register via Hub gRPC (MeshService.RegisterNode).
    This schema is preserved for backwards compatibility but the POST /workers
    endpoint has been removed. The Hub performs version validation and is the
    single source of truth for worker registration.
    """

    node_id: str
    endpoint: str
    p2p_endpoint: str = ""
    gpu_type: str = "unknown"
    gpu_memory_gb: float = 0.0
    compute_backend: str = "cpu"
    region: str = "unknown"
    capabilities: dict | None = None
    distensor_version: str = ""
    protocol_version: int = 0


class WorkerResponse(BaseModel):
    """Worker information."""

    id: str
    node_id: str
    provider_id: str
    endpoint: str
    p2p_endpoint: str
    gpu_type: str
    gpu_memory_gb: float
    compute_backend: str
    region: str
    status: str
    trust_score: float
    distensor_version: str
    is_alive: bool
    capabilities: dict


class WorkerListResponse(BaseModel):
    """List of workers."""

    items: list[WorkerResponse]
    total: int


# ============================================================================
# Allocations
# ============================================================================


class AllocationRequest(BaseModel):
    """Request for worker allocation.

    For ``worker_count > 1`` the topology degrees (``data_parallel``,
    ``tensor_parallel``, ``pipeline_parallel``) MUST multiply to equal
    ``worker_count``. See ADR-0007.
    """

    run_id: str
    compute_backends: list[str] | None = None
    min_gpu_memory_gb: float | None = None
    regions: list[str] | None = None
    min_trust_score: float = 0.5
    worker_count: int = Field(default=1, ge=1)
    data_parallel: int = Field(default=1, ge=1)
    tensor_parallel: int = Field(default=1, ge=1)
    pipeline_parallel: int = Field(default=1, ge=1)
    lease_duration_seconds: int = Field(default=3600, ge=60)


class AllocationResponse(BaseModel):
    """Allocation information."""

    id: str
    run_id: str
    worker_id: str
    node_id: str
    endpoint: str
    p2p_endpoint: str
    status: str
    lease_expires_at: float
    role: str
    dp_rank: int
    tp_rank: int
    pp_rank: int


class AllocationListResponse(BaseModel):
    """List of allocations."""

    items: list[AllocationResponse]
    total: int


# ============================================================================
# Usage
# ============================================================================


class UsageEventCreate(BaseModel):
    """Request to record a usage event."""

    run_id: str
    worker_id: str
    event_type: str
    duration_seconds: float = 0.0
    steps_completed: int = 0
    bytes_transferred: int = 0
    worker_signature: str | None = None
    metadata: dict | None = None


class UsageSummaryResponse(BaseModel):
    """Usage summary."""

    run_id: str
    total_duration_seconds: float
    total_steps: int
    total_bytes_transferred: int
    worker_count: int
    event_count: int
    total_flops: int = 0


class ProviderUsageResponse(BaseModel):
    """Provider usage summary."""

    provider_id: str
    total_duration_seconds: float
    total_steps: int
    total_bytes_transferred: int
    run_count: int
    worker_count: int
    total_flops: int = 0


# ============================================================================
# Admin
# ============================================================================


class ProviderResponse(BaseModel):
    """Provider information."""

    id: str
    email: str
    name: str
    is_active: bool
    trust_score: float
    worker_count: int
    created_at: datetime | None


class ProviderListResponse(BaseModel):
    """List of providers."""

    items: list[ProviderResponse]
    total: int


class AdminWorkerResponse(BaseModel):
    """Worker information for admin."""

    id: str
    node_id: str
    provider_id: str
    provider_email: str
    endpoint: str
    gpu_type: str
    compute_backend: str
    region: str
    status: str
    trust_score: float
    distensor_version: str
    is_active: bool
    created_at: datetime | None
    health_summary: str = "unknown"


class AdminWorkerListResponse(BaseModel):
    """List of workers for admin."""

    items: list[AdminWorkerResponse]
    total: int


# ============================================================================
# Auth / Onboarding
# ============================================================================


class RegisterUserRequest(BaseModel):
    """Self-service user (trainer) registration."""

    email: str = Field(..., max_length=255)
    name: str = Field(..., max_length=255)


class RegisterUserResponse(BaseModel):
    """User registration result. The raw API key is shown ONCE."""

    user_id: str
    api_key: str
    key_prefix: str


class RegisterProviderRequest(BaseModel):
    """Self-service provider (compute owner) registration."""

    email: str = Field(..., max_length=255)
    name: str = Field(..., max_length=255)


class RegisterProviderResponse(BaseModel):
    """Provider registration result. The raw API key is shown ONCE."""

    provider_id: str
    api_key: str
    key_prefix: str


class MeResponse(BaseModel):
    """Full account profile for the settings page."""

    user_id: str
    email: str
    name: str
    avatar_url: str | None = None
    roles: list[str]
    scopes: list[str]
    provider_id: str | None = None
    trust_score: float | None = None
    payout_method: str | None = None


class ApiKeyInfo(BaseModel):
    """API key metadata (never includes the secret)."""

    id: str
    name: str
    key_prefix: str
    owner_type: str
    scopes: list[str]
    is_active: bool
    created_at: float
    last_used_at: float | None = None


class CreateApiKeyRequest(BaseModel):
    """Request to create a new API key."""

    name: str = Field(default="default", max_length=255)
    owner_type: str = Field(default="user", pattern="^(user|provider)$")


class CreateApiKeyResponse(BaseModel):
    """New API key. The raw key is shown ONCE."""

    id: str
    api_key: str
    key_prefix: str


class AddProviderRoleResponse(BaseModel):
    """Response after adding the provider role to an existing user."""

    provider_id: str
    api_key: str
    key_prefix: str
    access_token: str
    roles: list[str]


# ============================================================================
# OAuth
# ============================================================================


class GoogleAuthorizeResponse(BaseModel):
    """Google OAuth authorization URL."""

    authorization_url: str
    state: str


class GoogleCallbackResponse(BaseModel):
    """Response after Google OAuth callback."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    api_key: str | None = None
    key_prefix: str | None = None
    is_new_user: bool = False


# ============================================================================
# Worker Metrics & Capacity
# ============================================================================


class WorkerMetricsPoint(BaseModel):
    """Single worker metrics snapshot."""

    timestamp: float
    gpu_utilization: float
    memory_utilization: float
    memory_allocated_bytes: int
    cpu_utilization: float


class WorkerMetricsResponse(BaseModel):
    """Time-series metrics for a worker."""

    node_id: str
    points: list[WorkerMetricsPoint]
    granularity: str = "live"  # "live" (Redis 1h) or "daily" (rollups)


class WorkerHealthCheck(BaseModel):
    """One environment health probe result."""

    name: str
    ok: bool
    detail: str


class WorkerHealthResponse(BaseModel):
    """Latest health snapshot for a worker."""

    node_id: str
    captured_at: float
    checks: list[WorkerHealthCheck]


class CapacityBucket(BaseModel):
    """Per-bucket worker capacity (e.g., per backend or region)."""

    total: int
    available: int
    total_memory_gb: float
    available_memory_gb: float


class CapacityResponse(BaseModel):
    """Aggregate global compute capacity."""

    total_workers: int
    available_workers: int
    total_memory_gb: float
    available_memory_gb: float
    by_backend: dict[str, CapacityBucket]
    by_region: dict[str, CapacityBucket]
