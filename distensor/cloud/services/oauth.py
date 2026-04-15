"""Google OAuth service for disTensor cloud.

Handles the OAuth 2.0 authorization code flow with Google and issues
JWT session tokens for authenticated web sessions.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from authlib.jose import jwt
from sqlalchemy import select

from distensor.cloud.db.models import User
from distensor.cloud.services.auth import AuthService

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient
    from distensor.cloud.config import CloudConfig

logger = logging.getLogger(__name__)

GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"

DEFAULT_SCOPES = ["openid", "email", "profile"]


@dataclass
class OAuthTokens:
    """Tokens returned after successful OAuth login."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = 86400
    api_key: str | None = None
    key_prefix: str | None = None
    is_new_user: bool = False
    roles: list[str] | None = None
    user_id: str | None = None
    provider_id: str | None = None
    name: str | None = None
    email: str | None = None
    avatar_url: str | None = None


class OAuthService:
    """Google OAuth 2.0 + JWT session token service."""

    def __init__(
        self,
        session: Session,
        config: CloudConfig,
        redis: RedisClient | None = None,
    ) -> None:
        self._session = session
        self._config = config
        self._redis = redis
        self._auth = AuthService(session, redis)

    def get_authorization_url(self, state: str | None = None) -> str:
        """Build Google OAuth authorization URL.

        Args:
            state: Optional CSRF state parameter. Generated if not provided.

        Returns:
            Authorization URL to redirect the user to.
        """
        import secrets
        from urllib.parse import urlencode

        if not state:
            state = secrets.token_urlsafe(32)

        params = {
            "client_id": self._config.google_client_id,
            "redirect_uri": self._config.oauth_redirect_uri,
            "response_type": "code",
            "scope": " ".join(DEFAULT_SCOPES),
            "state": state,
            "access_type": "offline",
            "prompt": "consent",
        }
        return f"{GOOGLE_AUTHORIZE_URL}?{urlencode(params)}", state

    async def handle_callback(self, code: str) -> OAuthTokens:
        """Exchange authorization code for tokens and create/find user.

        Args:
            code: Authorization code from Google callback.

        Returns:
            OAuthTokens with JWT session token and optional API key.

        Raises:
            ValueError: If token exchange or userinfo fetch fails.
        """
        import httpx

        # Exchange code for Google tokens
        async with httpx.AsyncClient() as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self._config.google_client_id,
                    "client_secret": self._config.google_client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": self._config.oauth_redirect_uri,
                },
            )
            if token_resp.status_code != 200:
                raise ValueError(f"Token exchange failed: {token_resp.text}")

            token_data = token_resp.json()
            google_access_token = token_data["access_token"]

            # Fetch user profile
            userinfo_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {google_access_token}"},
            )
            if userinfo_resp.status_code != 200:
                raise ValueError(f"Userinfo fetch failed: {userinfo_resp.text}")

            userinfo = userinfo_resp.json()

        google_sub = userinfo["sub"]
        email = userinfo["email"]
        name = userinfo.get("name", email.split("@")[0])
        avatar_url = userinfo.get("picture")
        email_verified = userinfo.get("email_verified", False)

        # Find or create user
        user, is_new = self._find_or_create_user(
            google_sub=google_sub,
            email=email,
            name=name,
            avatar_url=avatar_url,
            email_verified=email_verified,
        )

        # Issue JWT
        session_token = self._issue_jwt(user)

        # Issue API key for new users only
        api_key = None
        key_prefix = None
        if is_new:
            from distensor.cloud.services.onboarding import OnboardingService

            raw_key, record = self._auth.create_api_key(
                owner_id=str(user.id),
                owner_type="user",
                name="default",
                scopes=list(OnboardingService.DEFAULT_USER_SCOPES),
            )
            api_key = raw_key
            key_prefix = record.key_prefix

        roles = ["user"]
        provider_id_str = None
        if user.provider_id:
            roles.append("provider")
            provider_id_str = str(user.provider_id)

        return OAuthTokens(
            access_token=session_token,
            expires_in=self._config.jwt_expiry_seconds,
            api_key=api_key,
            key_prefix=key_prefix,
            is_new_user=is_new,
            roles=roles,
            user_id=str(user.id),
            provider_id=provider_id_str,
            name=user.name,
            email=user.email,
            avatar_url=user.avatar_url,
        )

    def _find_or_create_user(
        self,
        *,
        google_sub: str,
        email: str,
        name: str,
        avatar_url: str | None,
        email_verified: bool,
    ) -> tuple[User, bool]:
        """Find existing user by OAuth subject or email, or create a new one.

        Returns:
            Tuple of (user, is_new_user).
        """
        # First try by OAuth subject (exact match on provider + sub)
        stmt = select(User).where(
            User.oauth_provider == "google",
            User.oauth_subject == google_sub,
        )
        user = self._session.execute(stmt).scalar_one_or_none()
        if user:
            # Update profile fields on each login
            user.name = name
            user.avatar_url = avatar_url
            user.email_verified = email_verified
            self._session.flush()
            return user, False

        # Check if email already exists (link the OAuth identity)
        stmt = select(User).where(User.email == email)
        user = self._session.execute(stmt).scalar_one_or_none()
        if user:
            user.oauth_provider = "google"
            user.oauth_subject = google_sub
            user.avatar_url = avatar_url
            user.email_verified = email_verified
            self._session.flush()
            logger.info(f"Linked Google OAuth to existing user {user.id} ({email})")
            return user, False

        # Create new user
        user = User(
            email=email,
            name=name,
            oauth_provider="google",
            oauth_subject=google_sub,
            avatar_url=avatar_url,
            email_verified=email_verified,
        )
        self._session.add(user)
        self._session.flush()
        logger.info(f"Created new user {user.id} via Google OAuth ({email})")
        return user, True

    def _issue_jwt(self, user: User) -> str:
        """Issue a JWT session token for the user.

        Args:
            user: Authenticated user.

        Returns:
            Encoded JWT string.
        """
        now = int(time.time())
        roles = ["user"]
        provider_id = None
        if user.provider_id:
            roles.append("provider")
            provider_id = str(user.provider_id)
        payload = {
            "sub": str(user.id),
            "email": user.email,
            "name": user.name,
            "roles": roles,
            "provider_id": provider_id,
            "iat": now,
            "exp": now + self._config.jwt_expiry_seconds,
            "jti": uuid.uuid4().hex,
        }
        header = {"alg": self._config.jwt_algorithm}
        return jwt.encode(header, payload, self._config.jwt_secret).decode("utf-8")

    def validate_jwt(self, token: str) -> dict | None:
        """Validate a JWT session token.

        Args:
            token: Encoded JWT string.

        Returns:
            Decoded claims dict, or None if invalid/expired.
        """
        try:
            claims = jwt.decode(token, self._config.jwt_secret)
            claims.validate()
            return dict(claims)
        except Exception:
            return None
