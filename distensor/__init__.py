"""disTensor - Decentralized distributed training with explicit 4D parallelism control."""

# Data, neural network, and weights modules for distributed training
from distensor import data, nn, results, weights
from distensor.core.config import JobConfig, ParallelConfig, Requirements
from distensor.core.exceptions import (
    CheckpointError,
    CommunicationError,
    ConfigurationError,
    DataError,
    DisTensorError,
    JobError,
    MeshError,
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

__version__ = "0.1.0"

__all__ = [
    # Graph analysis
    "AnalyzedGraph",
    # Results
    "Attribution",
    # Mesh
    "Availability",
    "AvailabilityWindow",
    # Core
    "CheckpointError",
    "CommunicationError",
    "ConfigurationError",
    "CostBreakdown",
    "CostEstimate",
    # Data module
    "data",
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
    "NodeCategory",
    "NodeInfo",
    "ParallelConfig",
    "PartitionPlan",
    "Requirements",
    # Results module
    "results",
    "SessionError",
    "StageDefinition",
    "StageMapping",
    "StageTiming",
    "TensorParallelSpec",
    "TensorShardSpec",
    "TensorStats",
    "Timing",
    "TraceabilityError",
    "TrainingError",
    "ValidationError",
    "analyze_config_feasibility",
    "check_availability",
    "estimate_cost",
    "estimate_training_memory",
    "get_session",
    "init",
    "is_initialized",
    # Neural network module
    "nn",
    "profile_model",
    "query_mesh",
    "reset",
    "trace_model",
    "validate_stage_mapping",
    "validate_tensor_spec",
    # Weights module
    "weights",
]
