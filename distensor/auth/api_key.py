"""API key loading and validation.

disTensor is in the middle of a key-format migration:

* **v2 format** (``dt_u_...``, ``dt_p_...``) — issued by the cloud auth
  service (:mod:`distensor.cloud.services.auth`). The middle segment is
  the **owner type**: ``u`` for user/trainer keys, ``p`` for provider
  keys. The random part is 32 base64url characters (``[A-Za-z0-9_-]``)
  from ``secrets.token_urlsafe``.

* **Legacy format** (``dst_live_...``, ``dst_test_...``, ``dst_dev_...``)
  — from the pre-cloud-API days. The middle segment is the
  **environment** (live/test/dev). Still accepted so that existing
  credentials files and docs keep working during the transition.

``APIKey.parse`` accepts either format. Callers that care about the
distinction can check :attr:`APIKey.format` (``"v2"`` vs ``"legacy"``),
:attr:`APIKey.owner_type` (``"user"``/``"provider"``, v2 only), or the
legacy :attr:`APIKey.is_live` / :attr:`APIKey.is_test` / :attr:`APIKey.is_dev`
predicates which return ``False`` for v2 keys.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from distensor.core.exceptions import AuthenticationError

# v2: dt_(u|p)_<32 base64url chars> — produced by secrets.token_urlsafe.
V2_API_KEY_PATTERN = re.compile(r"^dt_(u|p)_[A-Za-z0-9_-]{32}$")

# Legacy: dst_(live|test|dev)_<32 alphanumeric chars>.
LEGACY_API_KEY_PATTERN = re.compile(r"^dst_(live|test|dev)_[a-zA-Z0-9]{32}$")

# Exported for backwards compatibility. Still referenced by
# ``tests/auth/test_api_key.py`` and downstream consumers that only need
# to check "is this string *shaped like* any valid API key".
API_KEY_PATTERN = LEGACY_API_KEY_PATTERN

API_KEY_ENV_VAR = "DISTENSOR_API_KEY"
CREDENTIALS_PATH = Path.home() / ".distensor" / "credentials"

_V2_OWNER_TYPE: dict[str, Literal["user", "provider"]] = {
    "u": "user",
    "p": "provider",
}


@dataclass(frozen=True)
class APIKey:
    """Validated API key.

    Attributes:
        value: The raw API key string.
        format: ``"v2"`` for ``dt_u_``/``dt_p_`` keys, ``"legacy"`` for
            ``dst_live_``/``dst_test_``/``dst_dev_`` keys.
        key_type: For v2 keys, the owner type as a word — ``"user"`` or
            ``"provider"``. For legacy keys, the environment —
            ``"live"``, ``"test"``, or ``"dev"``.
    """

    value: str
    format: Literal["v2", "legacy"]
    key_type: str

    @classmethod
    def parse(cls, key: str) -> "APIKey":
        """Parse and validate an API key in either format.

        Args:
            key: Raw API key string.

        Returns:
            Validated APIKey instance.

        Raises:
            AuthenticationError: If key format is invalid.
        """
        if not key:
            raise AuthenticationError("API key is empty")

        v2_match = V2_API_KEY_PATTERN.match(key)
        if v2_match:
            return cls(
                value=key,
                format="v2",
                key_type=_V2_OWNER_TYPE[v2_match.group(1)],
            )

        legacy_match = LEGACY_API_KEY_PATTERN.match(key)
        if legacy_match:
            return cls(
                value=key,
                format="legacy",
                key_type=legacy_match.group(1),
            )

        raise AuthenticationError(
            "Invalid API key format. Expected dt_u_<32chars> / dt_p_<32chars> "
            "(v2) or dst_(live|test|dev)_<32chars> (legacy)."
        )

    @property
    def owner_type(self) -> Literal["user", "provider"] | None:
        """Owner type for v2 keys (``"user"`` or ``"provider"``).

        Returns ``None`` for legacy ``dst_*`` keys, which don't encode
        the owner type.
        """
        if self.format != "v2":
            return None
        # key_type is already the word form for v2.
        return "user" if self.key_type == "user" else "provider"

    @property
    def is_user(self) -> bool:
        """True for v2 user (trainer) keys, False for provider or legacy."""
        return self.format == "v2" and self.key_type == "user"

    @property
    def is_provider(self) -> bool:
        """True for v2 provider keys, False for user or legacy."""
        return self.format == "v2" and self.key_type == "provider"

    @property
    def is_live(self) -> bool:
        """Check if this is a legacy live/production key.

        Returns ``False`` for v2 keys — they don't encode environment.
        """
        return self.format == "legacy" and self.key_type == "live"

    @property
    def is_test(self) -> bool:
        """Check if this is a legacy test/sandbox key."""
        return self.format == "legacy" and self.key_type == "test"

    @property
    def is_dev(self) -> bool:
        """Check if this is a legacy development key."""
        return self.format == "legacy" and self.key_type == "dev"

    @property
    def is_legacy(self) -> bool:
        """True if this is a legacy ``dst_*`` key."""
        return self.format == "legacy"

    @property
    def masked(self) -> str:
        """Return masked key for logging (shows prefix and last 4 chars).

        For legacy ``dst_live_a1b...o5p6`` → ``dst_live_a1b...o5p6``
        (12-char prefix + tail).
        For v2 ``dt_u_a1b2c3d...xyz0`` → ``dt_u_a1b2c3d...xyz0``
        (12-char prefix + tail).
        """
        return f"{self.value[:12]}...{self.value[-4:]}"

    def __repr__(self) -> str:
        return f"APIKey({self.masked})"


def load_api_key() -> APIKey | None:
    """Load API key from environment or credentials file.

    Priority:
    1. ``DISTENSOR_API_KEY`` environment variable
    2. ``~/.distensor/credentials`` file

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
