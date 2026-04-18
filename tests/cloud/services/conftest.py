"""Test fixtures for cloud service unit tests.

The production cloud models use Postgres-specific column types (``UUID(as_uuid=True)``
from ``sqlalchemy.dialects.postgresql`` and ``JSONB``). Those don't emit valid
DDL for SQLite by default, so a naive in-memory sqlite engine fails on
``Base.metadata.create_all`` with "unknown type UUID".

Rather than spin up a real Postgres (or add a ``testcontainers``
dependency to every test run), we register SQLite-dialect compile hooks
that translate the Postgres-specific types into sqlite-friendly
equivalents:

- ``UUID`` → ``CHAR(36)`` — SQLAlchemy's ``as_uuid=True`` machinery
  already encodes ``uuid.UUID`` values to their string form on bind and
  decodes on fetch, so the Python-side API is unchanged.
- ``JSONB`` → ``JSON`` — SQLite has a ``JSON`` type (via the json1
  extension, on by default in modern sqlite3), and SQLAlchemy's JSON
  codec handles dict ↔ text round-trip.

These hooks are process-global the moment the conftest is imported.
That's fine because they only activate on the ``sqlite`` dialect;
production Postgres behavior is unaffected.

A real-Postgres integration test slice lives elsewhere (skipped unless
``DATABASE_URL`` is set) and covers the Postgres-specific behaviors
(JSONB operators, concurrent lease acquisition) that a SQLite shim
can't faithfully simulate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from distensor.cloud.db.base import Base

if TYPE_CHECKING:
    from collections.abc import Generator

    from sqlalchemy.engine import Engine
    from sqlalchemy.orm import Session


@compiles(UUID, "sqlite")
def _sqlite_compile_uuid(_element, _compiler, **_kw) -> str:
    """Render Postgres ``UUID`` as ``CHAR(36)`` for SQLite DDL."""
    return "CHAR(36)"


@compiles(JSONB, "sqlite")
def _sqlite_compile_jsonb(_element, _compiler, **_kw) -> str:
    """Render Postgres ``JSONB`` as ``JSON`` for SQLite DDL."""
    return "JSON"


# Keep the top of the module clean — SQLAlchemy's event registration goes
# on a per-engine basis and the engine is fixture-scoped below.


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    """In-memory SQLite engine with every cloud model's schema created.

    Fresh engine per test so ORM identity maps don't leak across cases.
    """
    engine = create_engine("sqlite://", future=True)

    # SQLite doesn't enforce foreign keys by default; the cloud models
    # use them as real invariants (Allocation.worker_id references
    # Worker.id) so tests that would be silent-pass under Postgres
    # should be silent-pass here too.
    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """Fresh ORM session scoped to the engine fixture."""
    factory = sessionmaker(bind=db_engine, expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
    finally:
        session.close()
