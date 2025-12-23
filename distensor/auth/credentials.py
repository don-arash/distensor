"""Credential storage management."""

import os
from dataclasses import dataclass
from pathlib import Path

DISTENSOR_DIR = Path.home() / ".distensor"
CREDENTIALS_FILE = DISTENSOR_DIR / "credentials"
HUB_ENDPOINT_FILE = DISTENSOR_DIR / "hub_endpoint"
HUB_ENDPOINT_ENV_VAR = "DISTENSOR_HUB_ENDPOINT"


@dataclass
class CredentialStore:
    """Manage stored credentials and configuration."""

    @staticmethod
    def save_key(api_key: str, _profile: str = "default") -> None:
        """Save API key to credentials file.

        Args:
            api_key: The API key to save.
            _profile: Profile name (for future multi-profile support).
        """
        DISTENSOR_DIR.mkdir(parents=True, exist_ok=True)
        CREDENTIALS_FILE.write_text(api_key)
        # Set restrictive permissions (owner read/write only)
        CREDENTIALS_FILE.chmod(0o600)

    @staticmethod
    def delete_key(_profile: str = "default") -> bool:
        """Delete stored credentials.

        Args:
            _profile: Profile name (for future multi-profile support).

        Returns:
            True if credentials were deleted, False if not found.
        """
        if CREDENTIALS_FILE.exists():
            CREDENTIALS_FILE.unlink()
            return True
        return False

    @staticmethod
    def has_key() -> bool:
        """Check if credentials are stored.

        Returns:
            True if credentials file exists and is non-empty.
        """
        if CREDENTIALS_FILE.exists():
            return bool(CREDENTIALS_FILE.read_text().strip())
        return False

    @staticmethod
    def get_hub_endpoint() -> str | None:
        """Get stored hub endpoint.

        Priority:
        1. DISTENSOR_HUB_ENDPOINT environment variable
        2. ~/.distensor/hub_endpoint file

        Returns:
            Hub endpoint URL or None.
        """
        env_endpoint = os.environ.get(HUB_ENDPOINT_ENV_VAR)
        if env_endpoint:
            return env_endpoint

        if HUB_ENDPOINT_FILE.exists():
            content = HUB_ENDPOINT_FILE.read_text().strip()
            if content:
                return content

        return None

    @staticmethod
    def save_hub_endpoint(endpoint: str) -> None:
        """Save hub endpoint for future connections.

        Args:
            endpoint: The hub endpoint URL to save.
        """
        DISTENSOR_DIR.mkdir(parents=True, exist_ok=True)
        HUB_ENDPOINT_FILE.write_text(endpoint)

    @staticmethod
    def delete_hub_endpoint() -> bool:
        """Delete stored hub endpoint.

        Returns:
            True if endpoint was deleted, False if not found.
        """
        if HUB_ENDPOINT_FILE.exists():
            HUB_ENDPOINT_FILE.unlink()
            return True
        return False
