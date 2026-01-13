#!/usr/bin/env python3
"""Seed a development user and API key.

Usage:
    uv run python scripts/seed_dev_user.py
"""

from distensor.cloud.config import CloudConfig
from distensor.cloud.db.base import get_session_factory
from distensor.cloud.db.models import User
from distensor.cloud.services.auth import AuthService


def main() -> None:
    """Create a dev user and print API key."""
    config = CloudConfig()
    factory = get_session_factory(config)
    session = factory()

    try:
        # Check if dev user already exists
        existing = session.query(User).filter_by(email="dev@distensor.local").first()
        if existing:
            print(f"Dev user already exists: {existing.id}")
            # Create a new API key for existing user
            auth = AuthService(session)
            raw_key, api_key = auth.create_api_key(
                owner_id=str(existing.id),
                owner_type="user",
                name="Dev CLI Key",
                scopes=["admin", "runs:read", "runs:write", "workers:read"],
            )
            session.commit()
            print(f"\n{'=' * 60}")
            print("API Key created!")
            print(f"{'=' * 60}")
            print(f"\nAPI Key: {raw_key}")
            print("\nSet this in your environment or UI:")
            print(f"  export DISTENSOR_API_KEY='{raw_key}'")
            print("\nOr add to .env file:")
            print(f"  DISTENSOR_API_KEY={raw_key}")
            print(f"{'=' * 60}\n")
            return

        # Create dev user
        user = User(
            email="dev@distensor.local",
            name="Development User",
        )
        session.add(user)
        session.flush()

        print(f"Created dev user: {user.id}")

        # Create API key
        auth = AuthService(session)
        raw_key, _api_key = auth.create_api_key(
            owner_id=str(user.id),
            owner_type="user",
            name="Dev CLI Key",
            scopes=["admin", "runs:read", "runs:write", "workers:read"],
        )

        session.commit()

        print(f"\n{'=' * 60}")
        print("Development user and API key created!")
        print(f"{'=' * 60}")
        print(f"\nUser ID: {user.id}")
        print(f"Email: {user.email}")
        print(f"\nAPI Key: {raw_key}")
        print("\nSet this in your environment or UI:")
        print(f"  export DISTENSOR_API_KEY='{raw_key}'")
        print("\nOr add to .env file:")
        print(f"  DISTENSOR_API_KEY={raw_key}")
        print(f"{'=' * 60}\n")

    except Exception as e:
        session.rollback()
        print(f"Error: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
