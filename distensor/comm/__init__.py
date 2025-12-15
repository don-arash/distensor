"""Communication package for disTensor.

Provides type-safe wrappers and converters for protobuf messages.
"""

from distensor.comm.converters import (
    error_from_proto,
    error_to_proto,
    job_config_from_proto,
    job_config_to_proto,
    parallel_config_from_proto,
    parallel_config_to_proto,
    requirements_from_proto,
    requirements_to_proto,
)
from distensor.comm.messages import PROTOCOL_VERSION, make_version_header

__all__ = [
    "PROTOCOL_VERSION",
    "error_from_proto",
    "error_to_proto",
    "job_config_from_proto",
    "job_config_to_proto",
    "make_version_header",
    "parallel_config_from_proto",
    "parallel_config_to_proto",
    "requirements_from_proto",
    "requirements_to_proto",
]
