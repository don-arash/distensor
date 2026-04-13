"""Link users to providers for dual-role accounts.

Revision ID: 003_user_provider_link
Revises: 002_user_oauth
Create Date: 2026-04-13

Adds an optional FK from users to providers so a single OAuth account
can hold both the trainer and provider roles.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

# revision identifiers, used by Alembic.
revision: str = "003_user_provider_link"
down_revision: str = "002_user_oauth"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("provider_id", UUID(as_uuid=True), sa.ForeignKey("providers.id"), nullable=True),
    )
    op.create_index("ix_users_provider_id", "users", ["provider_id"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_users_provider_id", table_name="users")
    op.drop_column("users", "provider_id")
