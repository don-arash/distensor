"""Google OAuth router.

Endpoints for Google OAuth 2.0 login flow. Provides authorization URL
generation and callback handling. Returns a JWT session token (and an API
key for first-time users).

The ``state`` parameter is stored in Redis with a short TTL to prevent
CSRF. If Redis is unavailable, state validation is skipped in dev mode
and rejected in staging/prod.
"""

import secrets

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from distensor.cloud.api.deps import Config, DBSession, Redis
from distensor.cloud.services.oauth import OAuthService

router = APIRouter()

STATE_TTL_SECONDS = 600  # 10 minutes


class AuthorizeResponse(BaseModel):
    """Response with Google OAuth authorization URL."""

    authorization_url: str
    state: str


class OAuthCallbackResponse(BaseModel):
    """Response after successful OAuth callback."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    api_key: str | None = None
    key_prefix: str | None = None
    is_new_user: bool = False
    roles: list[str] = ["user"]
    user_id: str | None = None
    provider_id: str | None = None
    name: str | None = None
    email: str | None = None
    avatar_url: str | None = None


@router.get("/google/authorize", response_model=AuthorizeResponse)
async def google_authorize(config: Config, redis: Redis) -> AuthorizeResponse:
    """Generate Google OAuth authorization URL.

    Returns a URL to redirect the user to for Google sign-in.
    The ``state`` parameter is stored in Redis for CSRF validation.
    """
    if not config.google_client_id:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Google OAuth is not configured (GOOGLE_CLIENT_ID missing)",
        )

    state = secrets.token_urlsafe(32)

    # Store state in Redis for CSRF validation
    if redis:
        redis.store_token(f"oauth_state:{state}", {"valid": True}, ttl=STATE_TTL_SECONDS)

    svc = OAuthService(session=None, config=config, redis=redis)
    url, _ = svc.get_authorization_url(state=state)

    return AuthorizeResponse(authorization_url=url, state=state)


@router.get("/google/callback", response_model=OAuthCallbackResponse)
async def google_callback(
    code: str,
    state: str,
    db: DBSession,
    redis: Redis,
    config: Config,
) -> OAuthCallbackResponse:
    """Handle Google OAuth callback.

    Exchanges the authorization code for tokens, fetches the user profile,
    and returns a JWT session token. New users also receive an API key.
    """
    if not config.google_client_id:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Google OAuth is not configured",
        )

    # Validate CSRF state
    if redis:
        stored = redis.get_token(f"oauth_state:{state}")
        if not stored:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired OAuth state",
            )
        redis.revoke_token(f"oauth_state:{state}")
    elif config.environment != "dev":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OAuth state validation unavailable (Redis required)",
        )

    if not config.jwt_secret:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="JWT_SECRET is not configured",
        )

    svc = OAuthService(session=db, config=config, redis=redis)
    try:
        tokens = await svc.handle_callback(code)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e

    return OAuthCallbackResponse(
        access_token=tokens.access_token,
        token_type=tokens.token_type,
        expires_in=tokens.expires_in,
        api_key=tokens.api_key,
        key_prefix=tokens.key_prefix,
        is_new_user=tokens.is_new_user,
        roles=tokens.roles or ["user"],
        user_id=tokens.user_id,
        provider_id=tokens.provider_id,
        name=tokens.name,
        email=tokens.email,
        avatar_url=tokens.avatar_url,
    )
