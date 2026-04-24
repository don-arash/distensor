"""Centralized version and protocol constants.

This module is the single source of truth for:
- distensor package version (semantic versioning)
- Protocol version (for gRPC control plane compatibility)

Version Enforcement Rules:
- Hub (cloud) enforces exact distensor version match by default
- Protocol version uses major/minor compatibility: same major required,
  client minor <= server minor
"""

# Package version (semantic versioning)
# This is the authoritative source - pyproject.toml and __init__ import from here
__version__ = "0.2.1"

# Protocol version: (major << 16) | minor
# Current: 1.0 = 0x00010000 = 65536
PROTOCOL_VERSION_MAJOR = 1
PROTOCOL_VERSION_MINOR = 0
PROTOCOL_VERSION = (PROTOCOL_VERSION_MAJOR << 16) | PROTOCOL_VERSION_MINOR


def parse_protocol_version(encoded: int) -> tuple[int, int]:
    """Parse encoded protocol version into (major, minor) tuple.

    Args:
        encoded: Encoded version as uint32.

    Returns:
        Tuple of (major, minor) version numbers.
    """
    major = (encoded >> 16) & 0xFFFF
    minor = encoded & 0xFFFF
    return major, minor


def encode_protocol_version(major: int, minor: int) -> int:
    """Encode (major, minor) protocol version into uint32.

    Args:
        major: Major version number.
        minor: Minor version number.

    Returns:
        Encoded version as uint32.
    """
    return (major << 16) | minor


def is_protocol_compatible(client_version: int, server_version: int) -> bool:
    """Check if client and server protocol versions are compatible.

    Compatibility rules:
    - Same major version required
    - Client minor version can be <= server minor version

    Args:
        client_version: Client's encoded protocol version.
        server_version: Server's encoded protocol version.

    Returns:
        True if versions are compatible.
    """
    client_major, client_minor = parse_protocol_version(client_version)
    server_major, server_minor = parse_protocol_version(server_version)
    if client_major != server_major:
        return False
    return client_minor <= server_minor


def is_distensor_version_compatible(
    client_version: str,
    server_version: str,
    exact_match: bool = True,
) -> bool:
    """Check if client and server distensor versions are compatible.

    Args:
        client_version: Client's distensor version string (e.g., "0.1.0").
        server_version: Server's distensor version string.
        exact_match: If True, require exact version match (default for cloud_v1).
                     If False, allow compatible semver ranges.

    Returns:
        True if versions are compatible.
    """
    if exact_match:
        return client_version == server_version

    # Future: implement semver compatibility for non-exact matching
    # For now, cloud_v1 uses exact match policy
    return client_version == server_version
