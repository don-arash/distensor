"""Domain dataclasses for graph analysis and sharding configuration."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ShardDimension(Enum):
    """Dimension along which to shard a tensor."""

    UNSPECIFIED = "unspecified"
    ROW = "row"
    COLUMN = "column"
    NONE = "none"  # Replicate, no sharding


class GatherMode(Enum):
    """Communication mode for gathering sharded tensors."""

    UNSPECIFIED = "unspecified"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_REDUCE = "all_reduce"


@dataclass(frozen=True)
class StageDefinition:
    """Definition of a single pipeline stage.

    Attributes:
        stage_id: Unique stage identifier (0-indexed, contiguous)
        layer_names: List of module names in this stage
        start_layer: Starting layer index (inclusive)
        end_layer: Ending layer index (exclusive)
        estimated_compute_fraction: Fraction of total compute in this stage
    """

    stage_id: int
    layer_names: tuple[str, ...] = field(default_factory=tuple)
    start_layer: int = 0
    end_layer: int = 0
    estimated_compute_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stage_id": self.stage_id,
            "layer_names": list(self.layer_names),
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "estimated_compute_fraction": self.estimated_compute_fraction,
        }


@dataclass(frozen=True)
class StageMapping:
    """Explicit pipeline stage mapping for a model.

    Attributes:
        stages: List of stage definitions
    """

    stages: tuple[StageDefinition, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {"stages": [s.to_dict() for s in self.stages]}

    def get_stage_for_module(self, module_name: str) -> int | None:
        """Get stage ID for a given module name."""
        for stage in self.stages:
            if module_name in stage.layer_names:
                return stage.stage_id
        return None

    @property
    def num_stages(self) -> int:
        """Number of pipeline stages."""
        return len(self.stages)


@dataclass(frozen=True)
class TensorShardSpec:
    """Sharding specification for a single tensor/layer.

    Attributes:
        layer_name: Module name pattern (can be regex)
        param_name: Parameter name (e.g., "weight", "bias")
        shard_dim: Dimension along which to shard
        num_shards: Number of shards
        gather_mode: Communication mode for output
    """

    layer_name: str
    param_name: str = "weight"
    shard_dim: ShardDimension = ShardDimension.UNSPECIFIED
    num_shards: int = 1
    gather_mode: GatherMode = GatherMode.UNSPECIFIED

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "layer_name": self.layer_name,
            "param_name": self.param_name,
            "shard_dim": self.shard_dim.value,
            "num_shards": self.num_shards,
            "gather_mode": self.gather_mode.value,
        }


@dataclass(frozen=True)
class TensorParallelSpec:
    """Full tensor parallel specifications for a model (graph-level planning).

    Attributes:
        shard_specs: List of tensor sharding specifications
    """

    shard_specs: tuple[TensorShardSpec, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {"shard_specs": [s.to_dict() for s in self.shard_specs]}


# Alias to reduce confusion with runtime TP spec
GraphTensorParallelSpec = TensorParallelSpec


@dataclass(frozen=True)
class WorkerAssignment:
    """Assignment of workers to a stage.

    Attributes:
        stage_id: Pipeline stage ID
        worker_ids: UUIDs of assigned workers
        dp_rank: Data parallel rank
        tp_rank: Tensor parallel rank
    """

    stage_id: int
    worker_ids: tuple[str, ...] = field(default_factory=tuple)
    dp_rank: int = 0
    tp_rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "stage_id": self.stage_id,
            "worker_ids": list(self.worker_ids),
            "dp_rank": self.dp_rank,
            "tp_rank": self.tp_rank,
        }


@dataclass(frozen=True)
class PartitionPlan:
    """Complete partition plan for a model.

    Attributes:
        job_id: Job identifier
        stages: Pipeline stage definitions
        tensor_specs: Tensor parallel specifications
        worker_assignments: Worker to stage assignments
        graph_dot: Optional DOT format visualization
        stage_compute: Stage to compute fraction mapping
        stage_memory: Stage to memory bytes mapping
    """

    job_id: str = ""
    stages: tuple[StageDefinition, ...] = field(default_factory=tuple)
    tensor_specs: tuple[TensorShardSpec, ...] = field(default_factory=tuple)
    worker_assignments: tuple[WorkerAssignment, ...] = field(default_factory=tuple)
    graph_dot: str = ""
    stage_compute: dict[int, float] = field(default_factory=dict)
    stage_memory: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "job_id": self.job_id,
            "stages": [s.to_dict() for s in self.stages],
            "tensor_specs": [s.to_dict() for s in self.tensor_specs],
            "worker_assignments": [w.to_dict() for w in self.worker_assignments],
            "graph_dot": self.graph_dot,
            "stage_compute": {str(k): v for k, v in self.stage_compute.items()},
            "stage_memory": {str(k): v for k, v in self.stage_memory.items()},
        }

    @property
    def num_stages(self) -> int:
        """Number of pipeline stages."""
        return len(self.stages)
