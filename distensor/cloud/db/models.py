"""SQLAlchemy models for disTensor cloud database.

This module defines the core data models for the cloud control plane:
- Users (trainers)
- Providers (worker owners)
- Workers (compute nodes)
- Runs (training jobs)
- Allocations (run↔worker leases)
- LedgerEvents (usage tracking)
- APIKeys (authentication)
"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime  # noqa: TC003

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from distensor.cloud.db.base import Base


class RunStatus(enum.IntEnum):
    """Run lifecycle states."""

    UNSPECIFIED = 0
    PENDING = 1  # Submitted, waiting for resources
    QUEUED = 2  # In queue, resources being allocated
    RUNNING = 3  # Actively training
    PAUSED = 4  # Temporarily paused
    COMPLETED = 5  # Successfully finished
    FAILED = 6  # Failed with error
    CANCELLED = 7  # Cancelled by user


class AllocationStatus(enum.IntEnum):
    """Allocation states."""

    PENDING = 0  # Waiting to be claimed
    CLAIMED = 1  # Worker has claimed
    ACTIVE = 2  # Actively in use
    RELEASED = 3  # Released by trainer
    EXPIRED = 4  # Lease expired
    REVOKED = 5  # Revoked by admin


class LedgerEventType(enum.IntEnum):
    """Types of ledger events."""

    USAGE_START = 0  # Worker started on a run
    USAGE_END = 1  # Worker finished on a run
    USAGE_HEARTBEAT = 2  # Periodic usage update
    STEP_COMPLETED = 3  # Training step completed
    CHECKPOINT_SAVED = 4  # Checkpoint written


class User(Base):
    """Trainer account.

    Represents a user who can submit training runs and pay for compute.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    metadata_: Mapped[dict] = mapped_column(JSONB, default=dict, name="metadata")

    # OAuth fields (null for API-key-only accounts)
    oauth_provider: Mapped[str | None] = mapped_column(String(50))
    oauth_subject: Mapped[str | None] = mapped_column(String(255))
    avatar_url: Mapped[str | None] = mapped_column(String(512))
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False)

    # Dual-role: optional link to a Provider identity
    provider_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("providers.id"),
        unique=True,
    )

    # Relationships
    provider: Mapped[Provider | None] = relationship("Provider", foreign_keys=[provider_id])
    runs: Mapped[list[Run]] = relationship("Run", back_populates="user")
    api_keys: Mapped[list[APIKey]] = relationship("APIKey", back_populates="user")

    __table_args__ = (
        Index("ix_users_email", "email"),
        Index("ix_users_oauth", "oauth_provider", "oauth_subject", unique=True),
    )


class Provider(Base):
    """Worker owner account.

    Represents an entity that provides compute resources.
    """

    __tablename__ = "providers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    trust_score: Mapped[float] = mapped_column(Float, default=1.0)

    # Payout settings
    payout_method: Mapped[str | None] = mapped_column(String(50))
    payout_details: Mapped[dict] = mapped_column(JSONB, default=dict)

    # Relationships
    workers: Mapped[list[Worker]] = relationship("Worker", back_populates="provider")
    api_keys: Mapped[list[APIKey]] = relationship("APIKey", back_populates="provider")

    __table_args__ = (Index("ix_providers_email", "email"),)


class Worker(Base):
    """Compute node.

    Represents a machine that can execute training workloads.
    """

    __tablename__ = "workers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    node_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("providers.id"), nullable=False
    )

    # Network
    endpoint: Mapped[str] = mapped_column(String(255), nullable=False)
    p2p_endpoint: Mapped[str] = mapped_column(String(255), default="")

    # Hardware profile
    gpu_type: Mapped[str] = mapped_column(String(100), default="unknown")
    gpu_memory_gb: Mapped[float] = mapped_column(Float, default=0.0)
    compute_backend: Mapped[str] = mapped_column(String(50), default="cpu")
    region: Mapped[str] = mapped_column(String(100), default="unknown")

    # Status and health
    status: Mapped[str] = mapped_column(String(50), default="idle")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    trust_score: Mapped[float] = mapped_column(Float, default=1.0)

    # Version info
    distensor_version: Mapped[str] = mapped_column(String(50), default="")
    protocol_version: Mapped[int] = mapped_column(Integer, default=0)

    # Capabilities and metadata
    capabilities: Mapped[dict] = mapped_column(JSONB, default=dict)
    metadata_: Mapped[dict] = mapped_column(JSONB, default=dict, name="metadata")

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    last_heartbeat: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Relationships
    provider: Mapped[Provider] = relationship("Provider", back_populates="workers")
    allocations: Mapped[list[Allocation]] = relationship("Allocation", back_populates="worker")

    __table_args__ = (
        Index("ix_workers_node_id", "node_id"),
        Index("ix_workers_provider_id", "provider_id"),
        Index("ix_workers_compute_backend", "compute_backend"),
        Index("ix_workers_region", "region"),
        Index("ix_workers_status", "status"),
    )


class Run(Base):
    """Training run.

    Represents a training job submitted by a user.
    """

    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )

    # Status and progress
    status: Mapped[int] = mapped_column(Integer, default=RunStatus.PENDING)
    current_step: Mapped[int] = mapped_column(Integer, default=0)
    total_steps: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str] = mapped_column(Text, default="")

    # Configuration
    parallel_config: Mapped[dict] = mapped_column(JSONB, default=dict)
    run_config: Mapped[dict] = mapped_column(JSONB, default=dict)
    required_distensor_version: Mapped[str] = mapped_column(String(50), default="")
    required_protocol_version: Mapped[int] = mapped_column(Integer, default=0)

    # Artifacts
    checkpoint_uri: Mapped[str | None] = mapped_column(Text)
    logs_uri: Mapped[str | None] = mapped_column(Text)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Metadata
    metadata_: Mapped[dict] = mapped_column(JSONB, default=dict, name="metadata")

    # Relationships
    user: Mapped[User] = relationship("User", back_populates="runs")
    allocations: Mapped[list[Allocation]] = relationship("Allocation", back_populates="run")
    ledger_events: Mapped[list[LedgerEvent]] = relationship("LedgerEvent", back_populates="run")

    __table_args__ = (
        Index("ix_runs_user_id", "user_id"),
        Index("ix_runs_status", "status"),
        Index("ix_runs_created_at", "created_at"),
    )

    @property
    def progress(self) -> float:
        """Get completion progress as fraction."""
        if self.total_steps == 0:
            return 0.0
        return self.current_step / self.total_steps


class Allocation(Base):
    """Run-worker lease.

    Represents the assignment of a worker to a training run.
    """

    __tablename__ = "allocations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id"), nullable=False
    )
    worker_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("workers.id"), nullable=False
    )

    # Lease details
    status: Mapped[int] = mapped_column(Integer, default=AllocationStatus.PENDING)
    lease_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Role in the run
    role: Mapped[str] = mapped_column(String(50), default="worker")
    dp_rank: Mapped[int] = mapped_column(Integer, default=0)
    tp_rank: Mapped[int] = mapped_column(Integer, default=0)
    pp_rank: Mapped[int] = mapped_column(Integer, default=0)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Relationships
    run: Mapped[Run] = relationship("Run", back_populates="allocations")
    worker: Mapped[Worker] = relationship("Worker", back_populates="allocations")

    __table_args__ = (
        Index("ix_allocations_run_id", "run_id"),
        Index("ix_allocations_worker_id", "worker_id"),
        Index("ix_allocations_status", "status"),
        Index("ix_allocations_lease_expires_at", "lease_expires_at"),
    )


class LedgerEvent(Base):
    """Usage tracking event.

    Append-only ledger of usage events for billing and auditing.
    """

    __tablename__ = "ledger_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id"), nullable=False
    )
    worker_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("workers.id"), nullable=True
    )

    # Event details
    event_type: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Usage metrics
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    steps_completed: Mapped[int] = mapped_column(Integer, default=0)
    bytes_transferred: Mapped[int] = mapped_column(BigInteger, default=0)
    flops: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # Verification
    worker_signature: Mapped[str | None] = mapped_column(Text)
    trainer_acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)

    # Metadata
    metadata_: Mapped[dict] = mapped_column(JSONB, default=dict, name="metadata")

    # Relationships
    run: Mapped[Run] = relationship("Run", back_populates="ledger_events")

    __table_args__ = (
        Index("ix_ledger_events_run_id", "run_id"),
        Index("ix_ledger_events_worker_id", "worker_id"),
        Index("ix_ledger_events_timestamp", "timestamp"),
        Index("ix_ledger_events_event_type", "event_type"),
    )


class APIKey(Base):
    """API key for authentication.

    Stores hashed API keys for users and providers.
    """

    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)

    # Owner (one of user_id or provider_id must be set)
    user_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    provider_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("providers.id")
    )

    # Key details
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(8), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(255), nullable=False)

    # Permissions
    scopes: Mapped[list[str]] = mapped_column(JSONB, default=list)

    # Status
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Relationships
    user: Mapped[User | None] = relationship("User", back_populates="api_keys")
    provider: Mapped[Provider | None] = relationship("Provider", back_populates="api_keys")

    __table_args__ = (
        Index("ix_api_keys_key_prefix", "key_prefix"),
        Index("ix_api_keys_user_id", "user_id"),
        Index("ix_api_keys_provider_id", "provider_id"),
    )


class MetricRollupDaily(Base):
    """Daily aggregate of worker activity for fast long-window queries.

    Composite primary key on (worker_id, date). Idempotent UPSERTs from
    ``RollupService`` replace the row each time it is recomputed.
    """

    __tablename__ = "metric_rollups_daily"

    worker_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("workers.id"), primary_key=True
    )
    date: Mapped[date] = mapped_column(Date, primary_key=True)

    avg_gpu_util: Mapped[float] = mapped_column(Float, default=0.0)
    avg_cpu_util: Mapped[float] = mapped_column(Float, default=0.0)
    avg_mem_util: Mapped[float] = mapped_column(Float, default=0.0)
    uptime_seconds: Mapped[int] = mapped_column(Integer, default=0)
    steps_completed: Mapped[int] = mapped_column(Integer, default=0)
    flops: Mapped[int] = mapped_column(BigInteger, default=0)
    bytes_transferred: Mapped[int] = mapped_column(BigInteger, default=0)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    # Highest metric-point timestamp folded into this row. The hourly
    # rollup uses it to read only points newer than this on the next
    # tick, so the daily averages accumulate across all hours instead of
    # being clobbered by the most recent ~1h Redis snapshot.
    last_metric_ts: Mapped[float] = mapped_column(Float, default=0.0)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (Index("ix_metric_rollups_daily_date", "date"),)


class RunRollupDaily(Base):
    """Daily aggregate of run-level training stats.

    Computed from ``ledger_events`` STEP_COMPLETED entries.
    """

    __tablename__ = "run_rollups_daily"

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id"), primary_key=True
    )
    date: Mapped[date] = mapped_column(Date, primary_key=True)

    steps: Mapped[int] = mapped_column(Integer, default=0)
    flops: Mapped[int] = mapped_column(BigInteger, default=0)
    avg_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    active_workers: Mapped[int] = mapped_column(Integer, default=0)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (Index("ix_run_rollups_daily_date", "date"),)
