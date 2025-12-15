"""Proto serialization for graph analysis types."""

from typing import TYPE_CHECKING

from distensor.graph.types import (
    GatherMode,
    PartitionPlan,
    ShardDimension,
    StageDefinition,
    StageMapping,
    TensorParallelSpec,
    TensorShardSpec,
    WorkerAssignment,
)

if TYPE_CHECKING:
    from distensor.proto import config_pb2


# Map enum values to proto enum values
_SHARD_DIM_TO_PROTO = {
    ShardDimension.UNSPECIFIED: 0,  # SHARD_DIMENSION_UNSPECIFIED
    ShardDimension.ROW: 1,  # SHARD_DIMENSION_ROW
    ShardDimension.COLUMN: 2,  # SHARD_DIMENSION_COLUMN
    ShardDimension.NONE: 3,  # SHARD_DIMENSION_NONE
}

_PROTO_TO_SHARD_DIM = {v: k for k, v in _SHARD_DIM_TO_PROTO.items()}

_GATHER_MODE_TO_PROTO = {
    GatherMode.UNSPECIFIED: 0,  # GATHER_MODE_UNSPECIFIED
    GatherMode.ALL_GATHER: 1,  # GATHER_MODE_ALL_GATHER
    GatherMode.REDUCE_SCATTER: 2,  # GATHER_MODE_REDUCE_SCATTER
    GatherMode.ALL_REDUCE: 3,  # GATHER_MODE_ALL_REDUCE
}

_PROTO_TO_GATHER_MODE = {v: k for k, v in _GATHER_MODE_TO_PROTO.items()}


def stage_definition_to_proto(
    stage: StageDefinition,
) -> "config_pb2.StageDefinition":
    """Convert StageDefinition to protobuf message.

    Args:
        stage: Stage definition to convert

    Returns:
        Protobuf StageDefinition message
    """
    from distensor.proto import config_pb2

    return config_pb2.StageDefinition(
        stage_id=stage.stage_id,
        layer_names=list(stage.layer_names),
        start_layer=stage.start_layer,
        end_layer=stage.end_layer,
        estimated_compute_fraction=stage.estimated_compute_fraction,
    )


def stage_definition_from_proto(
    pb: "config_pb2.StageDefinition",
) -> StageDefinition:
    """Convert protobuf message to StageDefinition.

    Args:
        pb: Protobuf StageDefinition message

    Returns:
        StageDefinition dataclass
    """
    return StageDefinition(
        stage_id=pb.stage_id,
        layer_names=tuple(pb.layer_names),
        start_layer=pb.start_layer,
        end_layer=pb.end_layer,
        estimated_compute_fraction=pb.estimated_compute_fraction,
    )


def stage_mapping_to_proto(mapping: StageMapping) -> "config_pb2.StageMapping":
    """Convert StageMapping to protobuf message.

    Args:
        mapping: Stage mapping to convert

    Returns:
        Protobuf StageMapping message
    """
    from distensor.proto import config_pb2

    return config_pb2.StageMapping(
        stages=[stage_definition_to_proto(s) for s in mapping.stages],
    )


def stage_mapping_from_proto(pb: "config_pb2.StageMapping") -> StageMapping:
    """Convert protobuf message to StageMapping.

    Args:
        pb: Protobuf StageMapping message

    Returns:
        StageMapping dataclass
    """
    return StageMapping(
        stages=tuple(stage_definition_from_proto(s) for s in pb.stages),
    )


def tensor_shard_spec_to_proto(
    spec: TensorShardSpec,
) -> "config_pb2.TensorShardSpec":
    """Convert TensorShardSpec to protobuf message.

    Args:
        spec: Tensor shard spec to convert

    Returns:
        Protobuf TensorShardSpec message
    """
    from distensor.proto import config_pb2

    return config_pb2.TensorShardSpec(
        layer_name=spec.layer_name,
        param_name=spec.param_name,
        shard_dim=_SHARD_DIM_TO_PROTO[spec.shard_dim],
        num_shards=spec.num_shards,
        gather_mode=_GATHER_MODE_TO_PROTO[spec.gather_mode],
    )


def tensor_shard_spec_from_proto(
    pb: "config_pb2.TensorShardSpec",
) -> TensorShardSpec:
    """Convert protobuf message to TensorShardSpec.

    Args:
        pb: Protobuf TensorShardSpec message

    Returns:
        TensorShardSpec dataclass
    """
    return TensorShardSpec(
        layer_name=pb.layer_name,
        param_name=pb.param_name,
        shard_dim=_PROTO_TO_SHARD_DIM.get(pb.shard_dim, ShardDimension.UNSPECIFIED),
        num_shards=pb.num_shards or 1,
        gather_mode=_PROTO_TO_GATHER_MODE.get(pb.gather_mode, GatherMode.UNSPECIFIED),
    )


def tensor_parallel_spec_to_proto(
    spec: TensorParallelSpec,
) -> "config_pb2.TensorParallelSpec":
    """Convert TensorParallelSpec to protobuf message.

    Args:
        spec: Tensor parallel spec to convert

    Returns:
        Protobuf TensorParallelSpec message
    """
    from distensor.proto import config_pb2

    return config_pb2.TensorParallelSpec(
        shard_specs=[tensor_shard_spec_to_proto(s) for s in spec.shard_specs],
    )


def tensor_parallel_spec_from_proto(
    pb: "config_pb2.TensorParallelSpec",
) -> TensorParallelSpec:
    """Convert protobuf message to TensorParallelSpec.

    Args:
        pb: Protobuf TensorParallelSpec message

    Returns:
        TensorParallelSpec dataclass
    """
    return TensorParallelSpec(
        shard_specs=tuple(tensor_shard_spec_from_proto(s) for s in pb.shard_specs),
    )


def worker_assignment_to_proto(
    assignment: WorkerAssignment,
) -> "config_pb2.WorkerAssignment":
    """Convert WorkerAssignment to protobuf message.

    Args:
        assignment: Worker assignment to convert

    Returns:
        Protobuf WorkerAssignment message
    """
    from distensor.proto import common_pb2, config_pb2

    worker_protos = [common_pb2.WorkerId(uuid=wid) for wid in assignment.worker_ids]
    return config_pb2.WorkerAssignment(
        stage_id=assignment.stage_id,
        workers=worker_protos,
        dp_rank=assignment.dp_rank,
        tp_rank=assignment.tp_rank,
    )


def worker_assignment_from_proto(
    pb: "config_pb2.WorkerAssignment",
) -> WorkerAssignment:
    """Convert protobuf message to WorkerAssignment.

    Args:
        pb: Protobuf WorkerAssignment message

    Returns:
        WorkerAssignment dataclass
    """
    return WorkerAssignment(
        stage_id=pb.stage_id,
        worker_ids=tuple(w.uuid for w in pb.workers),
        dp_rank=pb.dp_rank,
        tp_rank=pb.tp_rank,
    )


def partition_plan_to_proto(plan: PartitionPlan) -> "config_pb2.PartitionPlan":
    """Convert PartitionPlan to protobuf message.

    Args:
        plan: Partition plan to convert

    Returns:
        Protobuf PartitionPlan message
    """
    from distensor.proto import common_pb2, config_pb2

    # Build visualization data
    viz = config_pb2.VisualizationData(
        graph_dot=plan.graph_dot,
        stage_compute={str(k): v for k, v in plan.stage_compute.items()},
        stage_memory={str(k): v for k, v in plan.stage_memory.items()},
    )

    return config_pb2.PartitionPlan(
        version=common_pb2.VersionHeader(protocol_version=65536),  # v1.0
        job_id=common_pb2.JobId(uuid=plan.job_id),
        stages=[stage_definition_to_proto(s) for s in plan.stages],
        tensor_specs=[tensor_shard_spec_to_proto(s) for s in plan.tensor_specs],
        worker_assignments=[worker_assignment_to_proto(w) for w in plan.worker_assignments],
        visualization=viz,
    )


def partition_plan_from_proto(pb: "config_pb2.PartitionPlan") -> PartitionPlan:
    """Convert protobuf message to PartitionPlan.

    Args:
        pb: Protobuf PartitionPlan message

    Returns:
        PartitionPlan dataclass
    """
    # Extract visualization data
    graph_dot = pb.visualization.graph_dot if pb.visualization else ""
    stage_compute = {}
    stage_memory = {}

    if pb.visualization:
        stage_compute = {int(k): v for k, v in pb.visualization.stage_compute.items()}
        stage_memory = {int(k): v for k, v in pb.visualization.stage_memory.items()}

    return PartitionPlan(
        job_id=pb.job_id.uuid if pb.job_id else "",
        stages=tuple(stage_definition_from_proto(s) for s in pb.stages),
        tensor_specs=tuple(tensor_shard_spec_from_proto(s) for s in pb.tensor_specs),
        worker_assignments=tuple(worker_assignment_from_proto(w) for w in pb.worker_assignments),
        graph_dot=graph_dot,
        stage_compute=stage_compute,
        stage_memory=stage_memory,
    )

