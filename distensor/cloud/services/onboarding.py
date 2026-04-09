"""Self-service account creation for users and providers.

Wraps AuthService to atomically create a User or Provider record together
with a default API key. The raw key is returned to the caller exactly once
and is never recoverable afterwards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import Provider, User
from distensor.cloud.services.auth import AuthService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


@dataclass
class RegisterUserResult:
    """Result of registering a new user."""

    user_id: str
    api_key: str
    key_prefix: str


@dataclass
class RegisterProviderResult:
    """Result of registering a new provider."""

    provider_id: str
    api_key: str
    key_prefix: str


class OnboardingService:
    """Self-service registration for users (trainers) and providers."""

    DEFAULT_USER_SCOPES: tuple[str, ...] = (
        "runs:read",
        "runs:write",
        "workers:read",
        "allocations:read",
        "allocations:write",
        "usage:read",
    )
    DEFAULT_PROVIDER_SCOPES: tuple[str, ...] = (
        "workers:read",
        "workers:write",
        "usage:read",
    )

    def __init__(self, session: Session, redis: RedisClient | None = None) -> None:
        self._session = session
        self._auth = AuthService(session, redis)

    def register_user(self, email: str, name: str) -> RegisterUserResult:
        """Create a User row and a default API key in one transaction.

        Args:
            email: Unique email address.
            name: Display name.

        Raises:
            ValueError: If email is already registered.
        """
        existing = self._session.execute(
            select(User).where(User.email == email)
        ).scalar_one_or_none()
        if existing is not None:
            raise ValueError(f"Email already registered: {email}")

        user = User(email=email, name=name)
        self._session.add(user)
        self._session.flush()

        raw_key, record = self._auth.create_api_key(
            owner_id=str(user.id),
            owner_type="user",
            name="default",
            scopes=list(self.DEFAULT_USER_SCOPES),
        )
        logger.info(f"Registered user {user.id} ({email})")
        return RegisterUserResult(
            user_id=str(user.id),
            api_key=raw_key,
            key_prefix=record.key_prefix,
        )

    def register_provider(self, email: str, name: str) -> RegisterProviderResult:
        """Create a Provider row and a default API key in one transaction.

        Args:
            email: Unique email address.
            name: Display name.

        Raises:
            ValueError: If email is already registered.
        """
        existing = self._session.execute(
            select(Provider).where(Provider.email == email)
        ).scalar_one_or_none()
        if existing is not None:
            raise ValueError(f"Email already registered: {email}")

        provider = Provider(email=email, name=name)
        self._session.add(provider)
        self._session.flush()

        raw_key, record = self._auth.create_api_key(
            owner_id=str(provider.id),
            owner_type="provider",
            name="default",
            scopes=list(self.DEFAULT_PROVIDER_SCOPES),
        )
        logger.info(f"Registered provider {provider.id} ({email})")
        return RegisterProviderResult(
            provider_id=str(provider.id),
            api_key=raw_key,
            key_prefix=record.key_prefix,
        )
