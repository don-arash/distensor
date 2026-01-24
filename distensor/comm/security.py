"""TLS and credential handling for gRPC communication."""

import os
from dataclasses import dataclass
from pathlib import Path

import grpc

from distensor.core.exceptions import SecurityError

CREDENTIALS_ENV_VAR = "DISTENSOR_API_KEY"
CREDENTIALS_FILE = Path.home() / ".distensor" / "credentials"


@dataclass(frozen=True)
class TLSConfig:
    """TLS configuration for secure connections.

    Example:
        >>> from pathlib import Path
        >>> from distensor.comm.security import TLSConfig
        >>> tls = TLSConfig(
        ...     private_key_path=Path("/path/to/key.pem"),
        ...     certificate_chain_path=Path("/path/to/cert.pem"),
        ... )
        >>> tls.verify
        True
    """

    root_certs_path: Path | None = None
    private_key_path: Path | None = None
    certificate_chain_path: Path | None = None
    verify: bool = True
    server_name_override: str | None = None


@dataclass
class Credentials:
    """API credentials for authentication."""

    api_key: str

    def __repr__(self) -> str:
        return "Credentials(api_key=***)"


def load_credentials(api_key: str | None = None) -> Credentials | None:
    """Load credentials from argument, environment, or file.

    Priority order:
    1. Explicit api_key argument
    2. DISTENSOR_API_KEY environment variable
    3. ~/.distensor/credentials file
    """
    if api_key:
        return Credentials(api_key=api_key)

    env_key = os.environ.get(CREDENTIALS_ENV_VAR)
    if env_key:
        return Credentials(api_key=env_key)

    if CREDENTIALS_FILE.exists():
        try:
            content = CREDENTIALS_FILE.read_text().strip()
            if content:
                return Credentials(api_key=content)
        except OSError:
            pass

    return None


def get_auth_metadata(credentials: Credentials | None) -> tuple[tuple[str, str], ...]:
    """Build authentication metadata for gRPC calls."""
    if not credentials:
        return ()
    return (("authorization", f"Bearer {credentials.api_key}"),)


def create_channel_credentials(
    tls_config: TLSConfig | None = None,
) -> grpc.ChannelCredentials:
    """Create gRPC channel credentials for TLS connections."""
    if tls_config is None:
        return grpc.ssl_channel_credentials()

    root_certs = None
    private_key = None
    certificate_chain = None

    try:
        if tls_config.root_certs_path:
            root_certs = tls_config.root_certs_path.read_bytes()
        if tls_config.private_key_path:
            private_key = tls_config.private_key_path.read_bytes()
        if tls_config.certificate_chain_path:
            certificate_chain = tls_config.certificate_chain_path.read_bytes()
    except OSError as e:
        raise SecurityError(
            "Failed to load TLS certificates",
            {"error": str(e)},
        ) from e

    return grpc.ssl_channel_credentials(
        root_certificates=root_certs,
        private_key=private_key,
        certificate_chain=certificate_chain,
    )


def create_insecure_channel(endpoint: str) -> grpc.Channel:
    """Create an insecure gRPC channel (for local development only)."""
    return grpc.insecure_channel(endpoint)


def create_secure_channel(
    endpoint: str,
    tls_config: TLSConfig | None = None,
) -> grpc.Channel:
    """Create a secure gRPC channel with TLS."""
    credentials = create_channel_credentials(tls_config)
    options = []
    if tls_config and tls_config.server_name_override:
        options.append(("grpc.ssl_target_name_override", tls_config.server_name_override))
    return grpc.secure_channel(endpoint, credentials, options=options or None)


def redact_credentials(text: str, credentials: Credentials | None) -> str:
    """Remove credential values from text for safe logging."""
    if not credentials:
        return text
    return text.replace(credentials.api_key, "***REDACTED***")
