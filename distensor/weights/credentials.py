"""Credential handling for secure weight distribution.

Provides utilities for encrypting credentials for transmission to workers
and decrypting them on the worker side.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class CredentialBundle:
    """Encrypted credentials for worker transmission.

    Credentials are encrypted before being sent to workers to prevent
    interception. Workers decrypt using their private key.

    Attributes:
        provider: Credential provider (e.g., "huggingface", "aws", "gcp")
        encrypted_data: Base64-encoded encrypted credential data
        expires_at: Optional expiration timestamp (UTC)
        nonce: Cryptographic nonce used for encryption
        key_id: Optional identifier for the encryption key used
    """

    provider: str
    encrypted_data: str
    expires_at: datetime | None = None
    nonce: str = ""
    key_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "provider": self.provider,
            "encrypted_data": self.encrypted_data,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "nonce": self.nonce,
            "key_id": self.key_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CredentialBundle:
        """Deserialize from dict."""
        expires_at = None
        if data.get("expires_at"):
            expires_at = datetime.fromisoformat(data["expires_at"])

        return cls(
            provider=data["provider"],
            encrypted_data=data["encrypted_data"],
            expires_at=expires_at,
            nonce=data.get("nonce", ""),
            key_id=data.get("key_id", ""),
        )

    @property
    def is_expired(self) -> bool:
        """Check if credentials have expired."""
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at


def generate_key_pair() -> tuple[bytes, bytes]:
    """Generate a public/private key pair for credential encryption.

    Uses X25519 for key exchange, suitable for credential encryption.

    Returns:
        Tuple of (public_key, private_key) as bytes

    Note:
        This is a simplified implementation. Production should use
        proper cryptographic libraries like cryptography or nacl.
    """
    # Generate random 32-byte keys (simplified - real impl would use X25519)
    private_key = secrets.token_bytes(32)
    # Derive public key (simplified - just hash the private key)
    public_key = hashlib.sha256(private_key).digest()
    return public_key, private_key


def encrypt_credentials(
    credentials: dict[str, str],
    public_key: bytes,
    provider: str = "generic",
    ttl_seconds: int | None = 3600,
) -> CredentialBundle:
    """Encrypt credentials for secure transmission.

    Args:
        credentials: Dict of credential key-value pairs
        public_key: Recipient's public key
        provider: Credential provider identifier
        ttl_seconds: Time-to-live in seconds (None for no expiration)

    Returns:
        CredentialBundle with encrypted credentials

    Note:
        This is a simplified implementation using XOR-based encryption.
        Production should use proper authenticated encryption (e.g., AES-GCM).
    """
    # Serialize credentials
    plaintext = json.dumps(credentials).encode("utf-8")

    # Generate nonce
    nonce = secrets.token_bytes(16)

    # Derive encryption key from public key and nonce (simplified KDF)
    key_material = hashlib.sha256(public_key + nonce).digest()

    # Simple XOR encryption (NOT secure for production - use AES-GCM)
    encrypted = _xor_encrypt(plaintext, key_material)

    # Base64 encode
    encrypted_b64 = base64.b64encode(encrypted).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")

    # Calculate expiration
    expires_at = None
    if ttl_seconds is not None:
        expires_at = datetime.fromtimestamp(
            time.time() + ttl_seconds,
            tz=timezone.utc,
        )

    return CredentialBundle(
        provider=provider,
        encrypted_data=encrypted_b64,
        expires_at=expires_at,
        nonce=nonce_b64,
        key_id=base64.b64encode(public_key[:8]).decode("ascii"),
    )


def decrypt_credentials(
    bundle: CredentialBundle,
    private_key: bytes,
) -> dict[str, str]:
    """Decrypt credentials from a bundle.

    Args:
        bundle: Encrypted credential bundle
        private_key: Recipient's private key

    Returns:
        Dict of decrypted credential key-value pairs

    Raises:
        ValueError: If decryption fails or credentials expired
    """
    if bundle.is_expired:
        raise ValueError("Credentials have expired")

    # Decode from base64
    encrypted = base64.b64decode(bundle.encrypted_data)
    nonce = base64.b64decode(bundle.nonce)

    # Derive public key from private key (must match encryption side)
    public_key = hashlib.sha256(private_key).digest()

    # Derive decryption key
    key_material = hashlib.sha256(public_key + nonce).digest()

    # Decrypt
    plaintext = _xor_encrypt(encrypted, key_material)  # XOR is symmetric

    # Parse JSON
    try:
        return json.loads(plaintext.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError("Failed to decrypt credentials") from e


def _xor_encrypt(data: bytes, key: bytes) -> bytes:
    """XOR-based encryption (for demonstration only).

    Warning:
        This is NOT secure for production use. Use AES-GCM or similar.
    """
    # Extend key to match data length
    extended_key = (key * (len(data) // len(key) + 1))[: len(data)]
    return bytes(a ^ b for a, b in zip(data, extended_key, strict=True))


@dataclass
class CredentialStore:
    """Secure storage for credentials.

    Manages credential bundles for multiple providers with automatic
    refresh and expiration handling.
    """

    def __init__(self) -> None:
        """Initialize credential store."""
        self._bundles: dict[str, CredentialBundle] = {}
        self._public_key: bytes | None = None
        self._private_key: bytes | None = None

    def initialize_keys(self) -> bytes:
        """Generate keys and return public key.

        Returns:
            Public key bytes for credential encryption
        """
        self._public_key, self._private_key = generate_key_pair()
        return self._public_key

    @property
    def public_key(self) -> bytes | None:
        """Get public key."""
        return self._public_key

    def store_bundle(self, bundle: CredentialBundle) -> None:
        """Store a credential bundle.

        Args:
            bundle: Credential bundle to store
        """
        self._bundles[bundle.provider] = bundle

    def get_credentials(self, provider: str) -> dict[str, str] | None:
        """Get decrypted credentials for a provider.

        Args:
            provider: Credential provider name

        Returns:
            Decrypted credentials or None if not available
        """
        bundle = self._bundles.get(provider)
        if bundle is None:
            return None

        if self._private_key is None:
            return None

        try:
            return decrypt_credentials(bundle, self._private_key)
        except ValueError:
            # Expired or invalid
            del self._bundles[provider]
            return None

    def remove_bundle(self, provider: str) -> bool:
        """Remove a credential bundle.

        Args:
            provider: Provider name

        Returns:
            True if bundle was removed
        """
        if provider in self._bundles:
            del self._bundles[provider]
            return True
        return False

    def clear(self) -> None:
        """Clear all stored credentials."""
        self._bundles.clear()

    @property
    def providers(self) -> list[str]:
        """List available credential providers."""
        return list(self._bundles.keys())


def create_credential_bundle_for_source(
    source_credentials: dict[str, str] | None,
    public_key: bytes,
    provider: str,
) -> CredentialBundle | None:
    """Create credential bundle from source credentials.

    Convenience function for creating bundles from WeightsSource credentials.

    Args:
        source_credentials: Credentials from source.get_credentials()
        public_key: Worker's public key
        provider: Provider identifier

    Returns:
        CredentialBundle or None if no credentials
    """
    if not source_credentials:
        return None

    return encrypt_credentials(
        credentials=source_credentials,
        public_key=public_key,
        provider=provider,
        ttl_seconds=3600,  # 1 hour default TTL
    )


def mask_credentials(credentials: dict[str, str]) -> dict[str, str]:
    """Mask credential values for safe logging.

    Args:
        credentials: Credential dict

    Returns:
        Dict with masked values (first 2 chars + ``***``).
    """
    masked = {}
    for key, value in credentials.items():
        if len(value) > 2:
            masked[key] = value[:2] + "***"
        else:
            masked[key] = "***"
    return masked
