"""Initial schema for disTensor cloud database.

Revision ID: 001_initial
Revises:
Create Date: 2026-01-11

Creates tables for:
- users (trainers)
- providers (worker owners)
- workers (compute nodes)
- runs (training jobs)
- allocations (run↔worker leases)
- ledger_events (usage tracking)
- api_keys (authentication)
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the initial cloud database schema."""
    # Users table (trainers)
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(255), unique=True, nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        sa.Column("is_active", sa.Boolean, default=True),
        sa.Column("metadata", postgresql.JSONB, default={}),
    )
    op.create_index("ix_users_email", "users", ["email"])

    # Providers table (worker owners)
    op.create_table(
        "providers",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(255), unique=True, nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        sa.Column("is_active", sa.Boolean, default=True),
        sa.Column("trust_score", sa.Float, default=1.0),
        sa.Column("payout_method", sa.String(50)),
        sa.Column("payout_details", postgresql.JSONB, default={}),
    )
    op.create_index("ix_providers_email", "providers", ["email"])

    # Workers table (compute nodes)
    op.create_table(
        "workers",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("node_id", sa.String(255), unique=True, nullable=False),
        sa.Column(
            "provider_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("providers.id"),
            nullable=False,
        ),
        sa.Column("endpoint", sa.String(255), nullable=False),
        sa.Column("p2p_endpoint", sa.String(255), default=""),
        sa.Column("gpu_type", sa.String(100), default="unknown"),
        sa.Column("gpu_memory_gb", sa.Float, default=0.0),
        sa.Column("compute_backend", sa.String(50), default="cpu"),
        sa.Column("region", sa.String(100), default="unknown"),
        sa.Column("status", sa.String(50), default="idle"),
        sa.Column("is_active", sa.Boolean, default=True),
        sa.Column("trust_score", sa.Float, default=1.0),
        sa.Column("distensor_version", sa.String(50), default=""),
        sa.Column("protocol_version", sa.Integer, default=0),
        sa.Column("capabilities", postgresql.JSONB, default={}),
        sa.Column("metadata", postgresql.JSONB, default={}),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            onupdate=sa.func.now(),
        ),
        sa.Column("last_heartbeat", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_workers_node_id", "workers", ["node_id"])
    op.create_index("ix_workers_provider_id", "workers", ["provider_id"])
    op.create_index("ix_workers_compute_backend", "workers", ["compute_backend"])
    op.create_index("ix_workers_region", "workers", ["region"])
    op.create_index("ix_workers_status", "workers", ["status"])

    # Runs table (training jobs)
    op.create_table(
        "runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id"),
            nullable=False,
        ),
        sa.Column("status", sa.Integer, default=1),  # RunStatus enum
        sa.Column("current_step", sa.Integer, default=0),
        sa.Column("total_steps", sa.Integer, default=0),
        sa.Column("error_message", sa.Text, default=""),
        sa.Column("parallel_config", postgresql.JSONB, default={}),
        sa.Column("run_config", postgresql.JSONB, default={}),
        sa.Column("required_distensor_version", sa.String(50), default=""),
        sa.Column("required_protocol_version", sa.Integer, default=0),
        sa.Column("checkpoint_uri", sa.Text),
        sa.Column("logs_uri", sa.Text),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("metadata", postgresql.JSONB, default={}),
    )
    op.create_index("ix_runs_user_id", "runs", ["user_id"])
    op.create_index("ix_runs_status", "runs", ["status"])
    op.create_index("ix_runs_created_at", "runs", ["created_at"])

    # Allocations table (run↔worker leases)
    op.create_table(
        "allocations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id"),
            nullable=False,
        ),
        sa.Column(
            "worker_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workers.id"),
            nullable=False,
        ),
        sa.Column("status", sa.Integer, default=0),  # AllocationStatus enum
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("role", sa.String(50), default="worker"),
        sa.Column("dp_rank", sa.Integer, default=0),
        sa.Column("tp_rank", sa.Integer, default=0),
        sa.Column("pp_rank", sa.Integer, default=0),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column("claimed_at", sa.DateTime(timezone=True)),
        sa.Column("released_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_allocations_run_id", "allocations", ["run_id"])
    op.create_index("ix_allocations_worker_id", "allocations", ["worker_id"])
    op.create_index("ix_allocations_status", "allocations", ["status"])
    op.create_index("ix_allocations_lease_expires_at", "allocations", ["lease_expires_at"])

    # Ledger events table (usage tracking)
    op.create_table(
        "ledger_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id"),
            nullable=False,
        ),
        sa.Column(
            "worker_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workers.id"),
            nullable=False,
        ),
        sa.Column("event_type", sa.Integer, nullable=False),  # LedgerEventType enum
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column("duration_seconds", sa.Float, default=0.0),
        sa.Column("steps_completed", sa.Integer, default=0),
        sa.Column("bytes_transferred", sa.BigInteger, default=0),
        sa.Column("worker_signature", sa.Text),
        sa.Column("trainer_acknowledged", sa.Boolean, default=False),
        sa.Column("metadata", postgresql.JSONB, default={}),
    )
    op.create_index("ix_ledger_events_run_id", "ledger_events", ["run_id"])
    op.create_index("ix_ledger_events_worker_id", "ledger_events", ["worker_id"])
    op.create_index("ix_ledger_events_timestamp", "ledger_events", ["timestamp"])
    op.create_index("ix_ledger_events_event_type", "ledger_events", ["event_type"])

    # API keys table (authentication)
    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id"),
        ),
        sa.Column(
            "provider_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("providers.id"),
        ),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("key_prefix", sa.String(8), nullable=False),
        sa.Column("key_hash", sa.String(255), nullable=False),
        sa.Column("scopes", postgresql.JSONB, default=[]),
        sa.Column("is_active", sa.Boolean, default=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_api_keys_key_prefix", "api_keys", ["key_prefix"])
    op.create_index("ix_api_keys_user_id", "api_keys", ["user_id"])
    op.create_index("ix_api_keys_provider_id", "api_keys", ["provider_id"])


def downgrade() -> None:
    """Revert the initial cloud database schema."""
    op.drop_table("api_keys")
    op.drop_table("ledger_events")
    op.drop_table("allocations")
    op.drop_table("runs")
    op.drop_table("workers")
    op.drop_table("providers")
    op.drop_table("users")
