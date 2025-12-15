"""Converters between Python dataclasses and protobuf messages."""

from typing import TYPE_CHECKING

from distensor.core.config import (
    JobConfig,
    ParallelConfig,
    Requirements,
)
from distensor.core.exceptions import DisTensorError

if TYPE_CHECKING:
    from distensor.proto import common_pb2, config_pb2, mesh_pb2


def parallel_config_to_proto(cfg: ParallelConfig) -> "config_pb2.ParallelConfig":
    """Convert ParallelConfig dataclass to protobuf message."""
    from distensor.proto import config_pb2

    return config_pb2.ParallelConfig(
        data_parallel=cfg.data_parallel,
        tensor_parallel=cfg.tensor_parallel,
        pipeline_parallel=cfg.pipeline_parallel,
        sequence_parallel=cfg.sequence_parallel,
        allreduce_op=cfg.allreduce_op,
    )


def parallel_config_from_proto(pb: "config_pb2.ParallelConfig") -> ParallelConfig:
    """Convert protobuf message to ParallelConfig dataclass."""
    return ParallelConfig(
        data_parallel=pb.data_parallel or 1,
        tensor_parallel=pb.tensor_parallel or 1,
        pipeline_parallel=pb.pipeline_parallel or 1,
        sequence_parallel=pb.sequence_parallel or 1,
        allreduce_op=pb.allreduce_op or "ring",
    )


def requirements_to_proto(req: Requirements) -> "mesh_pb2.Requirements":
    """Convert Requirements dataclass to protobuf message."""
    from distensor.proto import mesh_pb2

    return mesh_pb2.Requirements(
        min_gpu_memory_gb=req.min_gpu_memory_gb or 0.0,
        gpu_types=req.gpu_types or [],
        regions=req.regions or [],
        max_workers=req.max_workers or 0,
    )


def requirements_from_proto(pb: "mesh_pb2.Requirements") -> Requirements:
    """Convert protobuf message to Requirements dataclass."""
    return Requirements(
        min_gpu_memory_gb=pb.min_gpu_memory_gb if pb.min_gpu_memory_gb > 0 else None,
        gpu_types=list(pb.gpu_types) if pb.gpu_types else None,
        regions=list(pb.regions) if pb.regions else None,
        max_workers=pb.max_workers if pb.max_workers > 0 else None,
    )


def job_config_to_proto(cfg: JobConfig) -> "config_pb2.JobConfig":
    """Convert JobConfig dataclass to protobuf message."""
    from distensor.proto import config_pb2

    return config_pb2.JobConfig(
        timeout_hours=cfg.timeout_hours,
        packages=list(cfg.packages),
        environment=dict(cfg.environment),
    )


def job_config_from_proto(pb: "config_pb2.JobConfig") -> JobConfig:
    """Convert protobuf message to JobConfig dataclass."""
    return JobConfig(
        timeout_hours=pb.timeout_hours or 24.0,
        packages=list(pb.packages),
        environment=dict(pb.environment),
    )


def error_to_proto(err: DisTensorError) -> "common_pb2.Error":
    """Convert DisTensorError to protobuf Error message."""
    from distensor.core.exceptions import (
        CheckpointError,
        CommunicationError,
        ConfigurationError,
        JobError,
        MeshError,
        SessionError,
        ValidationError,
    )
    from distensor.proto import common_pb2

    code_map = {
        ConfigurationError: common_pb2.ERROR_CODE_CONFIGURATION,
        SessionError: common_pb2.ERROR_CODE_FAILED_PRECONDITION,
        MeshError: common_pb2.ERROR_CODE_MESH,
        JobError: common_pb2.ERROR_CODE_JOB,
        CommunicationError: common_pb2.ERROR_CODE_COMMUNICATION,
        CheckpointError: common_pb2.ERROR_CODE_CHECKPOINT,
        ValidationError: common_pb2.ERROR_CODE_VALIDATION,
    }
    code = code_map.get(type(err), common_pb2.ERROR_CODE_INTERNAL)
    details = {k: str(v) for k, v in err.details.items()}
    return common_pb2.Error(code=code, message=err.message, details=details)


def error_from_proto(pb: "common_pb2.Error") -> DisTensorError:
    """Convert protobuf Error message to DisTensorError."""
    from distensor.core.exceptions import (
        CheckpointError,
        CommunicationError,
        ConfigurationError,
        JobError,
        MeshError,
        ValidationError,
    )
    from distensor.proto import common_pb2

    code_map = {
        common_pb2.ERROR_CODE_CONFIGURATION: ConfigurationError,
        common_pb2.ERROR_CODE_MESH: MeshError,
        common_pb2.ERROR_CODE_JOB: JobError,
        common_pb2.ERROR_CODE_COMMUNICATION: CommunicationError,
        common_pb2.ERROR_CODE_CHECKPOINT: CheckpointError,
        common_pb2.ERROR_CODE_VALIDATION: ValidationError,
    }
    error_class = code_map.get(pb.code, DisTensorError)
    return error_class(pb.message, dict(pb.details))
