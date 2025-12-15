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
from distensor.mesh import (
    Availability,
    AvailabilityWindow,
    CostBreakdown,
    CostEstimate,
    FeasibilityReport,
    LayerProfile,
    MeshInfo,
    ModelProfile,
    analyze_config_feasibility,
    check_availability,
    estimate_cost,
    estimate_training_memory,
    profile_model,
    query_mesh,
)

__version__ = "0.1.0"

__all__ = [
    "Availability",
    "AvailabilityWindow",
    "CheckpointError",
    "CommunicationError",
    "ConfigurationError",
    "CostBreakdown",
    "CostEstimate",
    "DisTensorError",
    "FeasibilityReport",
    "JobConfig",
    "JobError",
    "LayerProfile",
    "MeshError",
    "MeshInfo",
    "Mode",
    "ModelProfile",
    "ParallelConfig",
    "Requirements",
    "SessionError",
    "ValidationError",
    "analyze_config_feasibility",
    "check_availability",
    "estimate_cost",
    "estimate_training_memory",
    "get_session",
    "init",
    "is_initialized",
    "profile_model",
    "query_mesh",
    "reset",
]
