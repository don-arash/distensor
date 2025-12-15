"""Message utilities and protocol version handling."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.proto import common_pb2

PROTOCOL_VERSION_MAJOR = 1
PROTOCOL_VERSION_MINOR = 0
PROTOCOL_VERSION = (PROTOCOL_VERSION_MAJOR << 16) | PROTOCOL_VERSION_MINOR


def make_version_header() -> "common_pb2.VersionHeader":
    """Create a VersionHeader with the current protocol version."""
    from distensor.proto import common_pb2

    return common_pb2.VersionHeader(protocol_version=PROTOCOL_VERSION)


def parse_version(encoded: int) -> tuple[int, int]:
    """Parse encoded version into (major, minor) tuple."""
    major = (encoded >> 16) & 0xFFFF
    minor = encoded & 0xFFFF
    return major, minor


def encode_version(major: int, minor: int) -> int:
    """Encode (major, minor) version into uint32."""
    return (major << 16) | minor


def is_compatible(client_version: int, server_version: int) -> bool:
    """Check if client and server versions are compatible.

    Compatibility rules:
    - Same major version required
    - Client minor version can be <= server minor version
    """
    client_major, client_minor = parse_version(client_version)
    server_major, server_minor = parse_version(server_version)
    if client_major != server_major:
        return False
    return client_minor <= server_minor
