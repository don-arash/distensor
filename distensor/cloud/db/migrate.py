"""Database migration runner for disTensor cloud.

This module is intended for container startup. It:
1) Waits for Postgres to become reachable.
2) Takes a Postgres advisory lock so only one process migrates at a time.
3) Runs `alembic upgrade head` (idempotent).
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MigrateConfig:
    """Configuration for startup migrations."""

    database_url: str
    wait_timeout_seconds: float = 60.0
    poll_interval_seconds: float = 1.0

    # A stable, arbitrary advisory-lock key for migrations.
    # Uses signed BIGINT space accepted by pg_advisory_lock.
    advisory_lock_key: int = 884_221_337_901_337_513


def _alembic_config(database_url: str) -> Config:
    """Create an Alembic Config for programmatic runs."""
    cfg = Config()
    cfg.set_main_option("sqlalchemy.url", database_url)
    # `script_location` is resolved relative to the current working directory
    # if it is a relative path. We point it at the package path, which works
    # in both source-tree and installed environments.
    cfg.set_main_option("script_location", "distensor/cloud/db/migrations")
    return cfg


def migrate(cfg: MigrateConfig) -> None:
    """Wait for DB and apply migrations.

    Args:
        cfg: Migration configuration.

    Raises:
        RuntimeError: If the database never becomes reachable or migration fails.
    """
    deadline = time.monotonic() + cfg.wait_timeout_seconds

    engine = create_engine(cfg.database_url, pool_pre_ping=True)
    try:
        while True:
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                break
            except SQLAlchemyError as e:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Database not reachable after {cfg.wait_timeout_seconds:.0f}s"
                    ) from e
                time.sleep(cfg.poll_interval_seconds)

        with engine.connect() as conn:
            # Serialize migrations across multiple containers/processes.
            conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": cfg.advisory_lock_key})
            try:
                alembic_cfg = _alembic_config(cfg.database_url)
                alembic_cfg.attributes["connection"] = conn
                command.upgrade(alembic_cfg, "head")
                logger.info("Database migrations applied (head).")
            finally:
                conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": cfg.advisory_lock_key})
    finally:
        engine.dispose()


def _load_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is required to run migrations")
    return url


def main() -> None:
    """CLI entrypoint for container startup migrations."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="disTensor cloud DB migrations (startup helper)")
    parser.add_argument(
        "--wait-timeout-seconds",
        type=float,
        default=60.0,
        help="Max time to wait for Postgres before failing (default: 60).",
    )
    parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=1.0,
        help="Polling interval while waiting for Postgres (default: 1).",
    )
    args = parser.parse_args()

    migrate(
        MigrateConfig(
            database_url=_load_database_url(),
            wait_timeout_seconds=args.wait_timeout_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
        )
    )


if __name__ == "__main__":
    main()

