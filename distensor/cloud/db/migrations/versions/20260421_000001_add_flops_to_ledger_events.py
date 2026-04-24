"""add flops to ledger_events and relax worker_id to nullable.

Revision ID: 20260421_000001
Revises: 003_user_provider_link
Create Date: 2026-04-21

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "20260421_000001"
down_revision: str = "003_user_provider_link"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "ledger_events",
        sa.Column("flops", sa.BigInteger(), nullable=True),
    )
    op.alter_column(
        "ledger_events",
        "worker_id",
        existing_type=sa.dialects.postgresql.UUID(as_uuid=True),
        nullable=True,
    )


def downgrade() -> None:
    op.alter_column(
        "ledger_events",
        "worker_id",
        existing_type=sa.dialects.postgresql.UUID(as_uuid=True),
        nullable=False,
    )
    op.drop_column("ledger_events", "flops")
