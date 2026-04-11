"""Auth and onboarding router.

Endpoints for creating trainer (user) and compute provider accounts. The raw
API key is returned exactly once and must be stored client-side immediately.

Authorization model
-------------------
- ``POST /auth/register`` (user/trainer): permitted *only* in the ``dev``
  environment. In ``staging``/``prod`` it requires an admin API key. This
  prevents anonymous account/key spam against public deployments.
- ``POST /auth/providers``: always requires an admin API key. Provider keys
  grant worker-registration rights and have billing impact, so they cannot
  be self-minted under any environment.

Dev bootstrap goes through ``scripts/seed_dev_accounts.py``, which talks to
``AuthService`` directly and does not depend on these endpoints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, status

from distensor.cloud.api.schemas import (
    RegisterProviderRequest,
    RegisterProviderResponse,
    RegisterUserRequest,
    RegisterUserResponse,
)
from distensor.cloud.services.onboarding import OnboardingService

if TYPE_CHECKING:
    from distensor.cloud.api.deps import (
        Config,
        CurrentUser,
        DBSession,
        Redis,
        RequireAdmin,
        RequireUser,
    )

router = APIRouter()


@router.get("/me")
async def get_current_user(auth: RequireUser) -> dict:
    """Return the authenticated caller's account info.

    Used by the TUI onboarding flow to validate a provider API key.
    Returns the account id, role, and scopes. 401 if the key is invalid.
    """
    role = "unknown"
    account_id = None
    if auth.provider_id:
        role = "provider"
        account_id = auth.provider_id
    elif auth.user_id:
        role = "user"
        account_id = auth.user_id
    return {
        "account_id": account_id,
        "role": role,
        "scopes": auth.scopes or [],
    }


@router.post(
    "/register",
    response_model=RegisterUserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    body: RegisterUserRequest,
    db: DBSession,
    redis: Redis,
    config: Config,
    auth: CurrentUser | None = None,
) -> RegisterUserResponse:
    """Create a trainer (user) account and default API key.

    Open in ``dev``; gated behind admin scope in ``staging``/``prod``.
    """
    if config.environment != "dev" and (
        auth is None or not auth.scopes or "admin" not in auth.scopes
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-service user registration is disabled; admin key required.",
        )

    svc = OnboardingService(db, redis)
    try:
        result = svc.register_user(email=body.email, name=body.name)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    return RegisterUserResponse(
        user_id=result.user_id,
        api_key=result.api_key,
        key_prefix=result.key_prefix,
    )


@router.post(
    "/providers",
    response_model=RegisterProviderResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_provider(
    body: RegisterProviderRequest,
    db: DBSession,
    redis: Redis,
    auth: RequireAdmin,
) -> RegisterProviderResponse:
    """Create a compute provider account and default API key.

    Always admin-only: provider keys can register workers and accrue billing,
    so they cannot be self-minted from the public internet.
    """
    del auth  # presence enforced by RequireAdmin dependency
    svc = OnboardingService(db, redis)
    try:
        result = svc.register_provider(email=body.email, name=body.name)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    return RegisterProviderResponse(
        provider_id=result.provider_id,
        api_key=result.api_key,
        key_prefix=result.key_prefix,
    )
