"""Authentication service for disTensor cloud.

Handles API key creation, validation, revocation, and run credentials.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal

from sqlalchemy import select

from distensor.cloud.db.models import APIKey, Provider, User

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)

# API key format: dt_<type>_<32 random chars>
API_KEY_PREFIX: str = "dt"
API_KEY_LENGTH: int = 32


@dataclass
class AuthResult:
    """Result of authentication attempt.

    Example:
        >>> from distensor.cloud.services.auth import AuthResult
        >>> result = AuthResult(success=True, user_id="user-1", scopes=["runs:read"])
        >>> result.success
        True
    """

    success: bool
    user_id: str | None = None
    provider_id: str | None = None
    scopes: list[str] | None = None
    error: str | None = None


@dataclass
class RunCredential:
    """Short-lived credential for a training run.

    Example:
        >>> from distensor.cloud.services.auth import RunCredential
        >>> cred = RunCredential(
        ...     run_id="run-1",
        ...     token="token",
        ...     worker_ids=["node-1"],
        ...     expires_at=1700000000.0,
        ...     scopes=["runs:read"],
        ... )
        >>> cred.run_id
        'run-1'
    """

    run_id: str
    token: str
    worker_ids: list[str]
    expires_at: float
    scopes: list[str]


class AuthService:
    """Service for API key and credential management.

    Provides authentication for trainers (users), providers, and run-scoped
    credentials for trainer↔worker authentication.

    Example:
        >>> from sqlalchemy import create_engine
        >>> from sqlalchemy.orm import sessionmaker
        >>> from distensor.cloud.services.auth import AuthService
        >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
        >>> Session = sessionmaker(bind=engine)
        >>> service = AuthService(Session())
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
        hash_rounds: int = 12,  # noqa: ARG002 — kept for API stability; SHA256 used in practice
        run_credential_ttl: int = 3600,
    ) -> None:
        """Initialize the auth service.

        Args:
            session: Database session.
            redis: Optional Redis client for credential caching.
            hash_rounds: Not used (we use SHA256 for speed, not bcrypt).
            run_credential_ttl: TTL for run credentials in seconds.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
        """
        self._session = session
        self._redis = redis
        self._run_credential_ttl = run_credential_ttl

    # =========================================================================
    # API Key Management
    # =========================================================================

    def create_api_key(
        self,
        owner_id: str,
        owner_type: Literal["user", "provider"],
        name: str,
        scopes: list[str] | None = None,
        expires_in_days: int | None = None,
    ) -> tuple[str, APIKey]:
        """Create a new API key.

        Args:
            owner_id: User or provider ID.
            owner_type: Type of owner.
            name: Human-readable key name.
            scopes: Permission scopes.
            expires_in_days: Optional expiry in days.

        Returns:
            Tuple of (raw_key, api_key_record).

        Raises:
            ValueError: If owner not found.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> raw_key, record = service.create_api_key(
            ...     owner_id="6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d",
            ...     owner_type="user",
            ...     name="CLI",
            ...     scopes=["runs:read"],
            ... )
        """
        owner_uuid = uuid.UUID(owner_id)

        # Verify owner exists
        if owner_type == "user":
            stmt = select(User).where(User.id == owner_uuid)
            owner = self._session.execute(stmt).scalar_one_or_none()
            if not owner:
                raise ValueError(f"User not found: {owner_id}")
        else:
            stmt = select(Provider).where(Provider.id == owner_uuid)
            owner = self._session.execute(stmt).scalar_one_or_none()
            if not owner:
                raise ValueError(f"Provider not found: {owner_id}")

        # Generate key
        type_prefix = "u" if owner_type == "user" else "p"
        random_part = secrets.token_urlsafe(API_KEY_LENGTH)[:API_KEY_LENGTH]
        raw_key = f"{API_KEY_PREFIX}_{type_prefix}_{random_part}"

        # Hash the key for storage
        key_hash = self._hash_key(raw_key)
        key_prefix = raw_key[:8]

        # Calculate expiry
        expires_at = None
        if expires_in_days:
            expires_at = datetime.now(timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            from datetime import timedelta

            expires_at = expires_at + timedelta(days=expires_in_days)

        # Create record
        api_key = APIKey(
            user_id=owner_uuid if owner_type == "user" else None,
            provider_id=owner_uuid if owner_type == "provider" else None,
            name=name,
            key_prefix=key_prefix,
            key_hash=key_hash,
            scopes=scopes or [],
            expires_at=expires_at,
        )

        self._session.add(api_key)
        self._session.flush()

        logger.info(f"Created API key {key_prefix}... for {owner_type} {owner_id}")
        return raw_key, api_key

    def validate_api_key(self, raw_key: str) -> AuthResult:
        """Validate an API key and return auth result.

        Args:
            raw_key: The raw API key to validate.

        Returns:
            AuthResult with user/provider info if valid.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> result = service.validate_api_key("dt_u_abcdefghijklmnopqrstuvwxyz123456")
        """
        if not raw_key or not raw_key.startswith(f"{API_KEY_PREFIX}_"):
            return AuthResult(success=False, error="Invalid key format")

        key_prefix = raw_key[:8]
        key_hash = self._hash_key(raw_key)

        # Find by prefix, then verify hash
        stmt = select(APIKey).where(
            APIKey.key_prefix == key_prefix,
            APIKey.is_active == True,  # noqa: E712
        )
        api_keys = self._session.execute(stmt).scalars().all()

        for api_key in api_keys:
            if hmac.compare_digest(api_key.key_hash, key_hash):
                # Check expiry
                if api_key.expires_at and api_key.expires_at < datetime.now(timezone.utc):
                    return AuthResult(success=False, error="API key expired")

                # Update last used
                api_key.last_used_at = datetime.now(timezone.utc)
                self._session.flush()

                return AuthResult(
                    success=True,
                    user_id=str(api_key.user_id) if api_key.user_id else None,
                    provider_id=str(api_key.provider_id) if api_key.provider_id else None,
                    scopes=api_key.scopes,
                )

        return AuthResult(success=False, error="Invalid API key")

    def revoke_api_key(self, key_id: str) -> bool:
        """Revoke an API key.

        Args:
            key_id: API key ID to revoke.

        Returns:
            True if revoked, False if not found.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> revoked = service.revoke_api_key("6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d")
        """
        try:
            key_uuid = uuid.UUID(key_id)
        except ValueError:
            return False

        stmt = select(APIKey).where(APIKey.id == key_uuid)
        api_key = self._session.execute(stmt).scalar_one_or_none()

        if not api_key:
            return False

        api_key.is_active = False
        self._session.flush()

        logger.info(f"Revoked API key {api_key.key_prefix}...")
        return True

    def list_api_keys(
        self,
        owner_id: str,
        owner_type: Literal["user", "provider"],
    ) -> list[APIKey]:
        """List API keys for an owner.

        Args:
            owner_id: User or provider ID.
            owner_type: Type of owner.

        Returns:
            List of API keys.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> keys = service.list_api_keys(
            ...     owner_id="6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d",
            ...     owner_type="user",
            ... )
        """
        owner_uuid = uuid.UUID(owner_id)

        if owner_type == "user":
            stmt = select(APIKey).where(APIKey.user_id == owner_uuid)
        else:
            stmt = select(APIKey).where(APIKey.provider_id == owner_uuid)

        return list(self._session.execute(stmt).scalars().all())

    # =========================================================================
    # Run Credentials
    # =========================================================================

    def create_run_credential(
        self,
        run_id: str,
        user_id: str,
        worker_ids: list[str],
        ttl: int | None = None,
    ) -> RunCredential:
        """Create a short-lived credential for a training run.

        This credential allows the trainer to authenticate with workers
        during the run, and allows workers to verify they're part of the run.

        Args:
            run_id: Run ID.
            user_id: User ID (trainer).
            worker_ids: List of allocated worker IDs.
            ttl: Optional custom TTL in seconds.

        Returns:
            RunCredential with token and metadata.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> credential = service.create_run_credential(
            ...     run_id="run-1",
            ...     user_id="user-1",
            ...     worker_ids=["node-1", "node-2"],
            ... )
        """
        token = f"{API_KEY_PREFIX}_r_{secrets.token_urlsafe(32)}"
        expires_at = time.time() + (ttl or self._run_credential_ttl)

        credential = RunCredential(
            run_id=run_id,
            token=token,
            worker_ids=worker_ids,
            expires_at=expires_at,
            scopes=["run:execute", "run:checkpoint", "run:metrics"],
        )

        # Store in Redis for fast validation
        if self._redis:
            self._redis.store_token(
                token,
                {
                    "run_id": run_id,
                    "user_id": user_id,
                    "worker_ids": worker_ids,
                    "scopes": credential.scopes,
                },
                ttl=ttl or self._run_credential_ttl,
            )

        logger.info(f"Created run credential for run {run_id}")
        return credential

    def validate_run_credential(
        self,
        token: str,
        worker_id: str | None = None,
    ) -> AuthResult:
        """Validate a run credential.

        Args:
            token: Run credential token.
            worker_id: Optional worker ID to verify membership.

        Returns:
            AuthResult with run info if valid.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> result = service.validate_run_credential("dt_r_token", worker_id="node-1")
        """
        if not token or not token.startswith(f"{API_KEY_PREFIX}_r_"):
            return AuthResult(success=False, error="Invalid run credential format")

        if not self._redis:
            return AuthResult(success=False, error="Credential validation unavailable")

        data = self._redis.get_token(token)
        if not data:
            return AuthResult(success=False, error="Run credential expired or invalid")

        # Verify worker membership if provided
        if worker_id and worker_id not in data.get("worker_ids", []):
            return AuthResult(success=False, error=f"Worker {worker_id} not in run allocation")

        return AuthResult(
            success=True,
            user_id=data.get("user_id"),
            scopes=data.get("scopes", []),
        )

    def revoke_run_credential(self, token: str) -> bool:
        """Revoke a run credential.

        Args:
            token: Run credential token.

        Returns:
            True if revoked.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.auth import AuthService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AuthService(Session())
            >>> revoked = service.revoke_run_credential("dt_r_token")
        """
        if self._redis:
            return self._redis.revoke_token(token)
        return False

    # =========================================================================
    # Helpers
    # =========================================================================

    def _hash_key(self, raw_key: str) -> str:
        """Hash an API key for storage.

        Uses SHA256 for fast validation. The key itself is cryptographically
        random, so bcrypt's slow hashing isn't necessary.

        Args:
            raw_key: Raw API key.

        Returns:
            Hex-encoded hash.
        """
        return hashlib.sha256(raw_key.encode()).hexdigest()
