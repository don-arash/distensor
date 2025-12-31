"""Sharding configuration classes for distributed model parallelism."""

from distensor.nn.sharding import apply, presets
from distensor.nn.sharding.spec import Replicate, Shard, ShardingSpec
from distensor.nn.sharding.stage_mapping import StageMapping

__all__ = [
    "Replicate",
    "Shard",
    "ShardingSpec",
    "StageMapping",
    "apply",
    "presets",
]
