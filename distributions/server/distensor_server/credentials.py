"""Credential storage via keyring with file fallback.

The provider API key is stored in the system keychain when available,
falling back to a chmod-600 JSON file at ~/.distensor/credentials.json.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SERVICE_NAME = "distensor-server"
FALLBACK_PATH = Path.home() / ".distensor" / "credentials.json"


@dataclass
class ProviderCredentials:
    """Resolved provider credentials.

    Attributes:
        api_key: The provider API key.
        source: Where the key was loaded from ("keychain", "file", "env").
    """

    api_key: str
    source: str


def load_credentials(hub_endpoint: str) -> ProviderCredentials | None:
    """Load the provider API key.

    Resolution order:
    1. DISTENSOR_API_KEY environment variable
    2. System keychain via keyring
    3. Fallback JSON file

    Args:
        hub_endpoint: Hub endpoint URL (used as keychain username).

    Returns:
        ProviderCredentials if found, None otherwise.
    """
    env_key = os.environ.get("DISTENSOR_API_KEY")
    if env_key:
        return ProviderCredentials(api_key=env_key, source="env")

    key = _read_keychain(hub_endpoint)
    if key:
        return ProviderCredentials(api_key=key, source="keychain")

    key = _read_file()
    if key:
        return ProviderCredentials(api_key=key, source="file")

    return None


def store_credentials(api_key: str, hub_endpoint: str) -> str:
    """Store the provider API key.

    Tries keychain first, falls back to file with a warning.

    Args:
        api_key: The provider API key to store.
        hub_endpoint: Hub endpoint URL (used as keychain username).

    Returns:
        Storage backend used ("keychain" or "file").
    """
    if _write_keychain(api_key, hub_endpoint):
        return "keychain"

    logger.warning(
        "No keychain backend available, storing credentials in %s "
        "(plaintext, chmod 600). Consider installing a keyring backend.",
        FALLBACK_PATH,
    )
    _write_file(api_key)
    return "file"


def has_credentials(hub_endpoint: str) -> bool:
    """Check if credentials are stored without loading the secret."""
    return load_credentials(hub_endpoint) is not None


def _read_keychain(hub_endpoint: str) -> str | None:
    """Read API key from system keychain."""
    try:
        import keyring

        return keyring.get_password(SERVICE_NAME, hub_endpoint)
    except Exception:
        logger.debug("Keychain read failed", exc_info=True)
        return None


def _write_keychain(api_key: str, hub_endpoint: str) -> bool:
    """Write API key to system keychain. Returns True on success."""
    try:
        import keyring

        keyring.set_password(SERVICE_NAME, hub_endpoint, api_key)
        return True
    except Exception:
        logger.debug("Keychain write failed", exc_info=True)
        return False


def _read_file() -> str | None:
    """Read API key from fallback JSON file."""
    if not FALLBACK_PATH.exists():
        return None
    try:
        data = json.loads(FALLBACK_PATH.read_text())
        return data.get("api_key")
    except Exception:
        logger.debug("Credential file read failed", exc_info=True)
        return None


def _write_file(api_key: str) -> None:
    """Write API key to fallback JSON file with restricted permissions."""
    FALLBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    FALLBACK_PATH.write_text(json.dumps({"api_key": api_key}))
    FALLBACK_PATH.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0600
