"""Neural network module — declare how a PyTorch model is sharded.

This is where a trainer starts: wrap a ``torch.nn.Module`` in
:class:`DistributedModel` and tell disTensor how to split it across pipeline
stages (``StageMapping``) and tensor-parallel ranks (``ShardingSpec``). The
result is a validated :class:`PartitionPlan` that downstream modules
(``training``, ``optim``) consume. Sharding declarations are explicit — there
is no auto-partitioner.

Public exports:

- :class:`DistributedModel`: Wraps a ``torch.nn.Module`` with a parallel
  configuration; the central handle a trainer holds.
- :class:`StageMapping`: Pipeline stage assignment (``stage_id -> module
  names``); ``StageMapping.from_dict`` accepts range syntax like
  ``"layers.0:8"``.
- :class:`ShardingSpec`: Tensor-parallel sharding rules per parameter pattern;
  required when ``tensor_parallel > 1``.
- :class:`Shard`, :class:`Replicate`: Per-tensor placements composed inside a
  ``ShardingSpec``.
- :class:`PartitionPlan`, :class:`StageInfo`: Validated execution plan
  produced from a sharding declaration.
- :class:`Analysis`, :func:`analyze_model`: Per-stage compute, memory, and
  parameter-count estimates used for scheduling hints.
- :class:`ModelConfig`, :class:`WeightsSource`, :func:`meta`,
  :func:`detect_model_config`, :func:`estimate_model_size`,
  :func:`get_model_structure`, :func:`get_module_names`,
  :func:`is_meta_device`, :func:`validate_sharding_for_model`: Helpers for
  large-model setup on meta device.

Example:
    Wrap a tiny model with a two-stage pipeline:

    >>> import torch.nn as nn
    >>> from distensor.core.config import ParallelConfig
    >>> from distensor.nn import DistributedModel, StageMapping
    >>>
    >>> model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2))
    >>> config = ParallelConfig(pipeline_parallel=2)
    >>> mapping = StageMapping.from_dict({0: ["0"], 1: ["1"]})
    >>> dist_model = DistributedModel(model, config, mapping)
    >>> dist_model.partition_plan.num_stages
    2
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
from distensor.nn.sharding import Replicate, Shard, ShardingSpec, StageMapping

__all__ = [
    "Analysis",
    "DistributedModel",
    "LossResult",
    "ModelConfig",
    "PartitionPlan",
    "Replicate",
    "Shard",
    "ShardingSpec",
    "StageInfo",
    "StageMapping",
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
