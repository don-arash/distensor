"""Database base configuration and session management."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

if TYPE_CHECKING:
    from collections.abc import Generator

    from sqlalchemy import Engine

    from distensor.cloud.config import CloudConfig


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine(config: CloudConfig | None = None) -> Engine:
    """Get or create the database engine.

    Args:
        config: Cloud configuration. If not provided, uses default config.

    Returns:
        SQLAlchemy engine instance.
    """
    global _engine
    if _engine is None:
        if config is None:
            from distensor.cloud.config import CloudConfig

            config = CloudConfig()
        _engine = create_engine(
            config.database_url,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
        )
    return _engine


def get_session_factory(config: CloudConfig | None = None) -> sessionmaker[Session]:
    """Get or create the session factory.

    Args:
        config: Cloud configuration.

    Returns:
        Session factory.
    """
    global _session_factory
    if _session_factory is None:
        engine = get_engine(config)
        _session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    return _session_factory


@contextmanager
def get_session(config: CloudConfig | None = None) -> Generator[Session, None, None]:
    """Context manager for database sessions.

    Args:
        config: Cloud configuration.

    Yields:
        Database session.
    """
    factory = get_session_factory(config)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(config: CloudConfig | None = None) -> None:
    """Initialize the database by creating all tables.

    Args:
        config: Cloud configuration.
    """
    engine = get_engine(config)
    Base.metadata.create_all(engine)


def reset_engine() -> None:
    """Reset the global engine (for testing)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
