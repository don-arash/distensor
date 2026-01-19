"""disTensor - Decentralized distributed training with explicit 4D parallelism control."""

# Version from centralized module (single source of truth)
# Data, neural network, profiling, training, and weights modules for distributed training
from distensor import checkpoint, data, nn, profiling, results, training, weights
from distensor.checkpoint import (
    CheckpointManifest,
    load_checkpoint,
    save_checkpoint,
)
from distensor.core.config import JobConfig, ParallelConfig, Requirements
from distensor.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    CheckpointError,
    CommunicationError,
    ConfigurationError,
    DataError,
    DisTensorError,
    JobError,
    MeshError,
    ProfilingError,
    RateLimitError,
    SessionError,
    TraceabilityError,
    TrainingError,
    ValidationError,
)
from distensor.core.modes import Mode
from distensor.core.session import get_session, init, is_initialized, reset
from distensor.graph import (
    AnalyzedGraph,
    GraphAnalyzer,
    NodeCategory,
    NodeInfo,
    PartitionPlan,
    StageDefinition,
    StageMapping,
    TensorParallelSpec,
    TensorShardSpec,
    trace_model,
    validate_stage_mapping,
    validate_tensor_spec,
)
from distensor.hub.planner import (
    BatchRecommendation,
    ModelSpecs,
    PlacementMapping,
    PlannerResult,
)
from distensor.mesh import (
    AllocatedWorker,
    AllocationConstraints,
    AllocationResult,
    Availability,
    AvailabilityWindow,
    CostBreakdown,
    CostEstimate,
    FeasibilityReport,
    LayerProfile,
    MeshInfo,
    ModelProfile,
    TrainingAllocation,
    analyze_config_feasibility,
    check_availability,
    estimate_cost,
    estimate_training_memory,
    plan_and_allocate,
    plan_parallelism,
    profile_model,
    query_mesh,
    release_allocation,
    request_allocation,
)
from distensor.profiling import ProfileResult, profile_training
from distensor.results import (
    Attribution,
    Diagnostics,
    Histogram,
    LossResult,
    MemorySnapshot,
    StageTiming,
    TensorStats,
    Timing,
)
from distensor.version import __version__

__all__ = [
    # Allocation (scaled)
    "AllocatedWorker",
    "AllocationConstraints",
    "AllocationResult",
    # Graph analysis
    "AnalyzedGraph",
    # Results
    "Attribution",
    # Auth exceptions
    "AuthenticationError",
    "AuthorizationError",
    # Mesh
    "Availability",
    "AvailabilityWindow",
    # Planner
    "BatchRecommendation",
    # Core
    "CheckpointError",
    "CheckpointManifest",
    "CommunicationError",
    "ConfigurationError",
    "CostBreakdown",
    "CostEstimate",
    "DataError",
    # Results
    "Diagnostics",
    "DisTensorError",
    "FeasibilityReport",
    "GraphAnalyzer",
    "Histogram",
    "JobConfig",
    "JobError",
    "LayerProfile",
    "LossResult",
    "MemorySnapshot",
    "MeshError",
    "MeshInfo",
    "Mode",
    "ModelProfile",
    # Planner
    "ModelSpecs",
    "NodeCategory",
    "NodeInfo",
    "ParallelConfig",
    "PartitionPlan",
    # Planner
    "PlacementMapping",
    "PlannerResult",
    # Profiling
    "ProfileResult",
    "ProfilingError",
    "RateLimitError",
    "Requirements",
    "SessionError",
    "StageDefinition",
    "StageMapping",
    "StageTiming",
    "TensorParallelSpec",
    "TensorShardSpec",
    "TensorStats",
    "Timing",
    "TraceabilityError",
    # Allocation (scaled)
    "TrainingAllocation",
    "TrainingError",
    "ValidationError",
    # Version
    "__version__",
    "analyze_config_feasibility",
    "check_availability",
    # Checkpoint module
    "checkpoint",
    # Data module
    "data",
    "estimate_cost",
    "estimate_training_memory",
    "get_session",
    "init",
    "is_initialized",
    "load_checkpoint",
    # Neural network module
    "nn",
    # Planner
    "plan_and_allocate",
    "plan_parallelism",
    "profile_model",
    # Profiling module
    "profile_training",
    "profiling",
    "query_mesh",
    # Allocation (scaled)
    "release_allocation",
    "request_allocation",
    "reset",
    # Results module
    "results",
    # Checkpoint functions
    "save_checkpoint",
    "trace_model",
    # Training module
    "training",
    "validate_stage_mapping",
    "validate_tensor_spec",
    # Weights module
    "weights",
]
