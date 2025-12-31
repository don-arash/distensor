"""Neural network module for distributed model training.

This module provides the core abstractions for distributed training:
- DistributedModel: Main wrapper for PyTorch models
- StageMapping: Pipeline stage configuration
- TensorParallelSpec: Tensor parallel sharding specification
- PartitionPlan: Validated execution plan
- Analysis: Model analysis for optimization
"""

from distensor.nn.analysis import Analysis, analyze_model
from distensor.nn.distributed_model import DistributedModel, LossResult
from distensor.nn.large_model import (
    ModelConfig,
    WeightsSource,
    detect_model_config,
    estimate_model_size,
    get_model_structure,
    get_module_names,
    is_meta_device,
    meta,
    validate_sharding_for_model,
)
from distensor.nn.partition_plan import PartitionPlan, StageInfo
from distensor.nn.sharding import Replicate, Shard, StageMapping, ShardingSpec

__all__ = [
    "Analysis",
    "DistributedModel",
    "LossResult",
    "ModelConfig",
    "PartitionPlan",
    "Replicate",
    "Shard",
    "StageInfo",
    "StageMapping",
    "ShardingSpec",
    "WeightsSource",
    "analyze_model",
    "detect_model_config",
    "estimate_model_size",
    "get_model_structure",
    "get_module_names",
    "is_meta_device",
    "meta",
    "validate_sharding_for_model",
]
