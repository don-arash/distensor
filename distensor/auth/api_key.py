"""API key loading and validation."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from distensor.core.exceptions import AuthenticationError

API_KEY_PATTERN = re.compile(r"^dst_(live|test|dev)_[a-zA-Z0-9]{32}$")
API_KEY_ENV_VAR = "DISTENSOR_API_KEY"
CREDENTIALS_PATH = Path.home() / ".distensor" / "credentials"


@dataclass(frozen=True)
class APIKey:
    """Validated API key.

    Attributes:
        value: The raw API key string.
        key_type: Type of key - "live", "test", or "dev".
    """

    value: str
    key_type: str

    @classmethod
    def parse(cls, key: str) -> "APIKey":
        """Parse and validate an API key.

        Args:
            key: Raw API key string.

        Returns:
            Validated APIKey instance.

        Raises:
            AuthenticationError: If key format is invalid.
        """
        if not key:
            raise AuthenticationError("API key is empty")

        match = API_KEY_PATTERN.match(key)
        if not match:
            raise AuthenticationError("Invalid API key format. Expected: dst_<type>_<32chars>")

        key_type = match.group(1)
        return cls(value=key, key_type=key_type)

    @property
    def is_live(self) -> bool:
        """Check if this is a live/production key."""
        return self.key_type == "live"

    @property
    def is_test(self) -> bool:
        """Check if this is a test/sandbox key."""
        return self.key_type == "test"

    @property
    def is_dev(self) -> bool:
        """Check if this is a development key."""
        return self.key_type == "dev"

    @property
    def masked(self) -> str:
        """Return masked key for logging (shows prefix and last 4 chars)."""
        return f"{self.value[:12]}...{self.value[-4:]}"

    def __repr__(self) -> str:
        return f"APIKey({self.masked})"


def load_api_key() -> APIKey | None:
    """Load API key from environment or credentials file.

    Priority:
    1. DISTENSOR_API_KEY environment variable
    2. ~/.distensor/credentials file

    Returns:
        Validated APIKey or None if not found.
    """
    env_key = os.environ.get(API_KEY_ENV_VAR)
    if env_key:
        return APIKey.parse(env_key)

    if CREDENTIALS_PATH.exists():
        content = CREDENTIALS_PATH.read_text().strip()
        if content:
            return APIKey.parse(content)

    return None


def require_api_key() -> APIKey:
    """Load API key, raising if not found.

    Returns:
        Validated APIKey.

    Raises:
        AuthenticationError: If no API key found.
    """
    key = load_api_key()
    if key is None:
        raise AuthenticationError(
            f"No API key found. Set {API_KEY_ENV_VAR} environment variable "
            f"or create {CREDENTIALS_PATH}"
        )
    return key
