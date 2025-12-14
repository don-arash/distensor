"""disTensor - Decentralized distributed training with explicit 4D parallelism control."""

from distensor.core.config import JobConfig, ParallelConfig, Requirements
from distensor.core.exceptions import (
    CheckpointError,
    CommunicationError,
    ConfigurationError,
    DisTensorError,
    JobError,
    MeshError,
    SessionError,
    ValidationError,
)
from distensor.core.modes import Mode
from distensor.core.session import get_session, init, is_initialized, reset

__version__ = "0.1.0"

__all__ = [
    "CheckpointError",
    "CommunicationError",
    "ConfigurationError",
    "DisTensorError",
    "JobConfig",
    "JobError",
    "MeshError",
    "Mode",
    "ParallelConfig",
    "Requirements",
    "SessionError",
    "ValidationError",
    "get_session",
    "init",
    "is_initialized",
    "reset",
]
