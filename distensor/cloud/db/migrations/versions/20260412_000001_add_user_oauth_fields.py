"""Add OAuth fields to users table.

Revision ID: 002_user_oauth
Revises: 001_initial
Create Date: 2026-04-12

Adds columns for Google OAuth identity linking:
- oauth_provider: OAuth provider name (e.g. "google")
- oauth_subject: Provider-specific user ID (Google "sub" claim)
- avatar_url: Profile picture URL
- email_verified: Whether the email is verified by the provider
- Unique index on (oauth_provider, oauth_subject)
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "002_user_oauth"
down_revision: str = "001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("oauth_provider", sa.String(50), nullable=True))
    op.add_column("users", sa.Column("oauth_subject", sa.String(255), nullable=True))
    op.add_column("users", sa.Column("avatar_url", sa.String(512), nullable=True))
    op.add_column(
        "users", sa.Column("email_verified", sa.Boolean(), nullable=False, server_default="false")
    )
    op.create_index(
        "ix_users_oauth", "users", ["oauth_provider", "oauth_subject"], unique=True
    )


def downgrade() -> None:
    op.drop_index("ix_users_oauth", table_name="users")
    op.drop_column("users", "email_verified")
    op.drop_column("users", "avatar_url")
    op.drop_column("users", "oauth_subject")
    op.drop_column("users", "oauth_provider")
