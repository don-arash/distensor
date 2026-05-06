"""add daily rollup tables for worker metrics and run training stats.

Revision ID: 20260506_000001
Revises: 20260421_000001
Create Date: 2026-05-06

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "20260506_000001"
down_revision: str = "20260421_000001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "metric_rollups_daily",
        sa.Column("worker_id", UUID(as_uuid=True), sa.ForeignKey("workers.id"), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("avg_gpu_util", sa.Float(), nullable=False, server_default="0"),
        sa.Column("avg_cpu_util", sa.Float(), nullable=False, server_default="0"),
        sa.Column("avg_mem_util", sa.Float(), nullable=False, server_default="0"),
        sa.Column("uptime_seconds", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("steps_completed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("flops", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("bytes_transferred", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_metric_ts", sa.Float(), nullable=False, server_default="0"),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("worker_id", "date"),
    )
    op.create_index("ix_metric_rollups_daily_date", "metric_rollups_daily", ["date"])

    op.create_table(
        "run_rollups_daily",
        sa.Column("run_id", UUID(as_uuid=True), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("steps", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("flops", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("avg_loss", sa.Float(), nullable=True),
        sa.Column("active_workers", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("run_id", "date"),
    )
    op.create_index("ix_run_rollups_daily_date", "run_rollups_daily", ["date"])


def downgrade() -> None:
    op.drop_index("ix_run_rollups_daily_date", table_name="run_rollups_daily")
    op.drop_table("run_rollups_daily")
    op.drop_index("ix_metric_rollups_daily_date", table_name="metric_rollups_daily")
    op.drop_table("metric_rollups_daily")
