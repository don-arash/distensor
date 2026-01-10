"""Message utilities and protocol version handling.

This module re-exports version constants from distensor.version (single source of truth)
and provides utilities for creating VersionHeader messages with both protocol and
distensor package versions.
"""

from typing import TYPE_CHECKING

from distensor.version import (
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_MAJOR,
    PROTOCOL_VERSION_MINOR,
    encode_protocol_version,
    is_distensor_version_compatible,
    is_protocol_compatible,
    parse_protocol_version,
)
from distensor.version import (
    __version__ as DISTENSOR_VERSION,
)

if TYPE_CHECKING:
    from distensor.proto import common_pb2

# Re-export for backwards compatibility
parse_version = parse_protocol_version
encode_version = encode_protocol_version
is_compatible = is_protocol_compatible

# Re-export version constants
__all__ = [
    "DISTENSOR_VERSION",
    "PROTOCOL_VERSION",
    "PROTOCOL_VERSION_MAJOR",
    "PROTOCOL_VERSION_MINOR",
    "encode_version",
    "is_compatible",
    "is_distensor_version_compatible",
    "make_version_header",
    "parse_version",
]


def make_version_header() -> "common_pb2.VersionHeader":
    """Create a VersionHeader with the current protocol and distensor versions.

    Returns:
        VersionHeader with protocol_version and distensor_version fields set.
    """
    from distensor.proto import common_pb2

    return common_pb2.VersionHeader(
        protocol_version=PROTOCOL_VERSION,
        distensor_version=DISTENSOR_VERSION,
    )
