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
- ``POST /auth/add-provider-role``: self-service for authenticated users
  to add the provider role to their account.

Dev bootstrap goes through ``scripts/seed_dev_accounts.py``, which talks to
``AuthService`` directly and does not depend on these endpoints.
"""

import uuid

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from distensor.cloud.api.deps import (
    Config,
    CurrentUser,
    DBSession,
    Redis,
    RequireAdmin,
    RequireUser,
)
from distensor.cloud.api.schemas import (
    AddProviderRoleResponse,
    ApiKeyInfo,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
    MeResponse,
    RegisterProviderRequest,
    RegisterProviderResponse,
    RegisterUserRequest,
    RegisterUserResponse,
)
from distensor.cloud.db.models import APIKey, Provider, User
from distensor.cloud.services.auth import AuthService
from distensor.cloud.services.onboarding import OnboardingService

router = APIRouter()


@router.get("/me", response_model=MeResponse)
async def get_me(auth: RequireUser, db: DBSession) -> MeResponse:
    """Return the authenticated caller's full profile.

    Includes roles, scopes, and optional provider info for dual-role accounts.
    """
    user = db.get(User, uuid.UUID(auth.user_id))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    roles = ["user"]
    provider_id = None
    trust_score = None
    payout_method = None
    if user.provider_id:
        roles.append("provider")
        provider_id = str(user.provider_id)
        provider = db.get(Provider, user.provider_id)
        if provider:
            trust_score = provider.trust_score
            payout_method = provider.payout_method

    return MeResponse(
        user_id=str(user.id),
        email=user.email,
        name=user.name,
        avatar_url=user.avatar_url,
        roles=roles,
        scopes=auth.scopes or [],
        provider_id=provider_id,
        trust_score=trust_score,
        payout_method=payout_method,
    )


@router.post(
    "/add-provider-role",
    response_model=AddProviderRoleResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_provider_role(
    auth: RequireUser,
    db: DBSession,
    redis: Redis,
    config: Config,
) -> AddProviderRoleResponse:
    """Add the provider role to an authenticated user account.

    Creates a Provider record linked to the user and issues a dt_p_ API key.
    Returns a fresh JWT with updated roles.
    """
    user = db.get(User, uuid.UUID(auth.user_id))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.provider_id:
        raise HTTPException(status_code=409, detail="Provider role already added")

    # Check if a Provider with matching email already exists (admin-created)
    existing = db.execute(
        select(Provider).where(Provider.email == user.email)
    ).scalar_one_or_none()

    if existing:
        provider = existing
    else:
        provider = Provider(email=user.email, name=user.name)
        db.add(provider)
        db.flush()

    user.provider_id = provider.id
    db.flush()

    auth_svc = AuthService(db, redis)
    raw_key, record = auth_svc.create_api_key(
        owner_id=str(provider.id),
        owner_type="provider",
        name="default",
        scopes=list(OnboardingService.DEFAULT_PROVIDER_SCOPES),
    )

    # Issue a new JWT with updated roles
    from distensor.cloud.services.oauth import OAuthService

    oauth_svc = OAuthService(session=db, config=config)
    new_jwt = oauth_svc._issue_jwt(user)

    return AddProviderRoleResponse(
        provider_id=str(provider.id),
        api_key=raw_key,
        key_prefix=record.key_prefix,
        access_token=new_jwt,
        roles=["user", "provider"],
    )


@router.get("/api-keys", response_model=list[ApiKeyInfo])
async def list_api_keys(auth: RequireUser, db: DBSession) -> list[ApiKeyInfo]:
    """List all API keys for the current user and their linked provider."""
    owner_ids = [auth.user_id]
    user = db.get(User, uuid.UUID(auth.user_id))
    if user and user.provider_id:
        owner_ids.append(str(user.provider_id))

    stmt = select(APIKey).where(
        APIKey.is_active.is_(True),
        (APIKey.user_id.in_([uuid.UUID(i) for i in owner_ids]))
        | (APIKey.provider_id.in_([uuid.UUID(i) for i in owner_ids]))
    )
    keys = db.execute(stmt).scalars().all()
    return [
        ApiKeyInfo(
            id=str(k.id),
            name=k.name,
            key_prefix=k.key_prefix,
            owner_type="provider" if k.provider_id else "user",
            scopes=k.scopes or [],
            is_active=k.is_active,
            created_at=k.created_at.timestamp(),
            last_used_at=k.last_used_at.timestamp() if k.last_used_at else None,
        )
        for k in keys
    ]


@router.post(
    "/api-keys",
    response_model=CreateApiKeyResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_api_key(
    body: CreateApiKeyRequest,
    auth: RequireUser,
    db: DBSession,
    redis: Redis,
) -> CreateApiKeyResponse:
    """Create a new API key for the user or their linked provider."""
    user = db.get(User, uuid.UUID(auth.user_id))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if body.owner_type == "provider":
        if not user.provider_id:
            raise HTTPException(status_code=400, detail="No provider role on this account")
        owner_id = str(user.provider_id)
        scopes = list(OnboardingService.DEFAULT_PROVIDER_SCOPES)
    else:
        owner_id = auth.user_id
        scopes = list(OnboardingService.DEFAULT_USER_SCOPES)

    auth_svc = AuthService(db, redis)
    raw_key, record = auth_svc.create_api_key(
        owner_id=owner_id,
        owner_type=body.owner_type,
        name=body.name,
        scopes=scopes,
    )
    return CreateApiKeyResponse(
        id=str(record.id),
        api_key=raw_key,
        key_prefix=record.key_prefix,
    )


@router.delete("/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_api_key(
    key_id: str,
    auth: RequireUser,
    db: DBSession,
    redis: Redis,
) -> None:
    """Revoke an API key belonging to the current user or their linked provider."""
    user = db.get(User, uuid.UUID(auth.user_id))
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    key = db.get(APIKey, uuid.UUID(key_id))
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")

    # Verify ownership
    owner_ids = {user.id}
    if user.provider_id:
        owner_ids.add(user.provider_id)
    if key.user_id not in owner_ids and key.provider_id not in owner_ids:
        raise HTTPException(status_code=403, detail="Not your API key")

    auth_svc = AuthService(db, redis)
    auth_svc.revoke_api_key(str(key.id))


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
