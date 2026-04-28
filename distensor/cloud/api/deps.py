"""Dependency injection for FastAPI endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from distensor.cloud.cache.redis_client import RedisClient
from distensor.cloud.config import CloudConfig
from distensor.cloud.db.base import get_session_factory
from distensor.cloud.services.accounting import AccountingService
from distensor.cloud.services.allocation import AllocationService
from distensor.cloud.services.auth import AuthResult, AuthService
from distensor.cloud.services.run import RunService
from distensor.cloud.services.telemetry import TelemetryService
from distensor.cloud.services.worker_registry import WorkerRegistryService

if TYPE_CHECKING:
    from collections.abc import Generator

# Global instances (initialized on startup)
_config: CloudConfig | None = None
_redis: RedisClient | None = None
_telemetry: TelemetryService | None = None


def init_dependencies(config: CloudConfig) -> None:
    """Initialize global dependencies on app startup.

    Args:
        config: Cloud configuration.
    """
    global _config, _redis, _telemetry
    _config = config

    # Initialize Redis
    _redis = RedisClient(config.redis_url)
    if not _redis.ping():
        import logging

        logging.warning("Redis not available, some features will be limited")
        _redis = None

    # Initialize telemetry (in-memory for MVP)
    _telemetry = TelemetryService()


def shutdown_dependencies() -> None:
    """Shutdown global dependencies."""
    global _redis
    if _redis:
        _redis.close()
        _redis = None


def get_config() -> CloudConfig:
    """Get cloud configuration."""
    if _config is None:
        return CloudConfig()
    return _config


def get_redis() -> RedisClient | None:
    """Get Redis client."""
    return _redis


def get_db() -> Generator[Session, None, None]:
    """Get database session."""
    config = get_config()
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


# Type aliases for dependency injection
DBSession = Annotated[Session, Depends(get_db)]
Redis = Annotated[RedisClient | None, Depends(get_redis)]
Config = Annotated[CloudConfig, Depends(get_config)]


def get_auth_service(db: DBSession, redis: Redis) -> AuthService:
    """Get auth service instance."""
    return AuthService(db, redis)


def get_run_service(db: DBSession, redis: Redis) -> RunService:
    """Get run service instance."""
    return RunService(db, redis)


def get_worker_registry_service(
    db: DBSession, redis: Redis, config: Config
) -> WorkerRegistryService:
    """Get worker registry service instance."""
    return WorkerRegistryService(db, redis, config.heartbeat_ttl_seconds)


def get_allocation_service(db: DBSession, redis: Redis, config: Config) -> AllocationService:
    """Get allocation service instance."""
    return AllocationService(db, redis, config.lease_default_ttl_seconds)


def get_accounting_service(db: DBSession) -> AccountingService:
    """Get accounting service instance."""
    return AccountingService(db)


def get_telemetry_service() -> TelemetryService:
    """Get telemetry service instance."""
    if _telemetry is None:
        return TelemetryService()
    return _telemetry


# Service type aliases
AuthSvc = Annotated[AuthService, Depends(get_auth_service)]
RunSvc = Annotated[RunService, Depends(get_run_service)]
WorkerRegistrySvc = Annotated[WorkerRegistryService, Depends(get_worker_registry_service)]
AllocationSvc = Annotated[AllocationService, Depends(get_allocation_service)]
AccountingSvc = Annotated[AccountingService, Depends(get_accounting_service)]
TelemetrySvc = Annotated[TelemetryService, Depends(get_telemetry_service)]


async def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
    auth_svc: AuthSvc = None,
    config: Config = None,
) -> AuthResult:
    """Validate API key or JWT and return current user.

    Supports:
    - ``Authorization: Bearer <api_key>`` — API key auth
    - ``Authorization: Bearer <jwt>`` — JWT session token (from OAuth)
    - ``X-API-Key: <api_key>`` — API key auth (header)
    """
    token = None

    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
    elif x_api_key:
        token = x_api_key

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key or token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Try JWT first if token doesn't look like an API key
    if not token.startswith("dt_") and config and config.jwt_secret:
        from distensor.cloud.services.oauth import OAuthService

        oauth_svc = OAuthService(session=None, config=config)
        claims = oauth_svc.validate_jwt(token)
        if claims:
            scopes = [
                "runs:read",
                "runs:write",
                "workers:read",
                "allocations:read",
                "allocations:write",
                "usage:read",
            ]
            if claims.get("provider_id"):
                scopes.append("workers:write")
            return AuthResult(
                success=True,
                user_id=claims.get("sub"),
                provider_id=claims.get("provider_id"),
                scopes=scopes,
            )

    # Fall back to API key validation
    result = auth_svc.validate_api_key(token)
    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=result.error or "Invalid API key or token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return result


async def get_optional_current_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
    auth_svc: AuthSvc = None,
    config: Config = None,
) -> AuthResult | None:
    """Like ``get_current_user`` but returns None when no credentials are sent.

    Used by endpoints that are public in some environments but admin-gated in
    others (e.g. self-service registration).
    """
    if not authorization and not x_api_key:
        return None
    return await get_current_user(authorization, x_api_key, auth_svc, config)


async def require_user(
    auth: Annotated[AuthResult, Depends(get_current_user)],
) -> AuthResult:
    """Require authenticated user."""
    if not auth.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User authentication required",
        )
    return auth


async def require_provider(
    auth: Annotated[AuthResult, Depends(get_current_user)],
) -> AuthResult:
    """Require authenticated provider."""
    if not auth.provider_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Provider authentication required",
        )
    return auth


async def require_admin(
    auth: Annotated[AuthResult, Depends(get_current_user)],
) -> AuthResult:
    """Require admin scope."""
    if not auth.scopes or "admin" not in auth.scopes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return auth


# Auth type aliases
CurrentUser = Annotated[AuthResult, Depends(get_current_user)]
OptionalCurrentUser = Annotated[AuthResult | None, Depends(get_optional_current_user)]
RequireUser = Annotated[AuthResult, Depends(require_user)]
RequireProvider = Annotated[AuthResult, Depends(require_provider)]
RequireAdmin = Annotated[AuthResult, Depends(require_admin)]
