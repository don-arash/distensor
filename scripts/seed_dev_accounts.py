#!/usr/bin/env python3
"""Seed sandbox dev accounts for the cloud console.

Creates (or rotates the API key for):
  - dev trainer:  dev@distensor.local            (scopes: runs + workers)
  - dev provider: provider@distensor.local       (scopes: workers + usage)

Both keys are printed once at the end so you can paste them into the
console login screen at http://localhost:5173.

Usage:
  uv run python scripts/seed_dev_accounts.py

Requires the cloud DB to be running and migrated:
  make cloud-up && make cloud-db-upgrade
"""

from __future__ import annotations

import sys

from sqlalchemy import select

from distensor.cloud.config import CloudConfigBuilder
from distensor.cloud.db.base import get_session_factory
from distensor.cloud.db.models import Provider, User
from distensor.cloud.services.auth import AuthService

DEV_USER_EMAIL = "dev@distensor.local"
DEV_PROVIDER_EMAIL = "provider@distensor.local"


def _ensure_user(session, email: str, name: str) -> User:
    user = session.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if user is not None:
        return user
    user = User(email=email, name=name)
    session.add(user)
    session.flush()
    return user


def _ensure_provider(session, email: str, name: str) -> Provider:
    provider = session.execute(
        select(Provider).where(Provider.email == email)
    ).scalar_one_or_none()
    if provider is not None:
        return provider
    provider = Provider(email=email, name=name)
    session.add(provider)
    session.flush()
    return provider


def main() -> int:
    config = CloudConfigBuilder.from_env()
    if config.environment != "dev":
        print(
            f"Refusing to seed dev accounts: cloud environment is "
            f"{config.environment!r}, not 'dev'. This script mints an admin "
            "API key and must never run against staging/prod databases. "
            "Set DISTENSOR_ENV=dev if this is genuinely a sandbox.",
            file=sys.stderr,
        )
        return 2
    factory = get_session_factory(config)
    session = factory()

    try:
        auth = AuthService(session)

        user = _ensure_user(session, DEV_USER_EMAIL, "Sandbox Trainer")
        user_key, _ = auth.create_api_key(
            owner_id=str(user.id),
            owner_type="user",
            name="sandbox-console",
            scopes=["admin", "runs:read", "runs:write", "workers:read", "allocations:read"],
        )

        provider = _ensure_provider(session, DEV_PROVIDER_EMAIL, "Sandbox Provider")
        provider_key, _ = auth.create_api_key(
            owner_id=str(provider.id),
            owner_type="provider",
            name="sandbox-console",
            scopes=["workers:read", "workers:write", "usage:read"],
        )

        session.commit()

        bar = "=" * 70
        print()
        print(bar)
        print("Sandbox dev accounts ready — paste these keys into the console.")
        print(bar)
        print()
        print(f"Trainer  ({DEV_USER_EMAIL})")
        print(f"  user_id:  {user.id}")
        print(f"  api_key:  {user_key}")
        print()
        print(f"Provider ({DEV_PROVIDER_EMAIL})")
        print(f"  provider_id: {provider.id}")
        print(f"  api_key:     {provider_key}")
        print()
        print("Console:  http://localhost:5173")
        print("API:      http://localhost:8000")
        print()
        print("Tip — point sandbox workers at this provider with:")
        print(f"  export DISTENSOR_API_KEY={provider_key}")
        print("  make sandbox-cloud-up")
        print(bar)
        print()
        return 0
    except Exception as e:
        session.rollback()
        print(f"Error: {e}", file=sys.stderr)
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
