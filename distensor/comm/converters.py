"""Converters between Python dataclasses and protobuf messages."""

from typing import TYPE_CHECKING

from distensor.core.config import (
    JobConfig,
    ParallelConfig,
    Requirements,
)
from distensor.core.exceptions import DisTensorError

if TYPE_CHECKING:
    from distensor.mesh.types import (
        Availability,
        CostEstimate,
        MeshInfo,
        ModelProfile,
    )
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


# --- Mesh type converters ---


def mesh_info_from_proto(pb: "mesh_pb2.MeshInfo") -> "MeshInfo":
    """Convert protobuf MeshInfo to domain MeshInfo."""
    from datetime import datetime

    from distensor.mesh.types import AvailabilityWindow, MeshInfo

    # Convert timestamp
    queried_at = (
        datetime.fromtimestamp(pb.queried_at.seconds + pb.queried_at.nanos / 1e9)
        if pb.queried_at.seconds
        else datetime.now()
    )

    # Convert availability windows
    windows = []
    for w in pb.availability_windows:
        start = datetime.fromtimestamp(w.start.seconds + w.start.nanos / 1e9)
        end = datetime.fromtimestamp(w.end.seconds + w.end.nanos / 1e9)
        windows.append(
            AvailabilityWindow(
                start_time=start,
                end_time=end,
                expected_workers=w.worker_count,
                confidence=1.0,
            )
        )

    return MeshInfo(
        total_workers=pb.total_workers,
        available_workers=pb.available_workers,
        gpu_breakdown=dict(pb.gpu_breakdown),
        region_breakdown=dict(pb.region_breakdown),
        availability_windows=windows,
        queried_at=queried_at,
    )


def availability_from_proto(
    pb: "mesh_pb2.Availability",
    workers_required: int,
) -> "Availability":
    """Convert protobuf Availability to domain Availability."""
    from datetime import datetime, timedelta

    from distensor.mesh.types import Availability

    # Estimate start time and wait minutes from duration
    estimated_wait_minutes = None
    estimated_start_time = None
    if pb.estimated_wait_time.seconds > 0:
        estimated_wait_minutes = pb.estimated_wait_time.seconds // 60
        estimated_start_time = datetime.now() + timedelta(seconds=pb.estimated_wait_time.seconds)

    return Availability(
        feasible=pb.feasible,
        workers_available=pb.worker_count,
        workers_required=workers_required,
        estimated_start_time=estimated_start_time,
        estimated_wait_minutes=estimated_wait_minutes,
        issues=list(pb.issues),
        confidence=pb.confidence if pb.confidence else 1.0,
    )


def model_profile_to_proto(profile: "ModelProfile") -> "mesh_pb2.ModelProfile":
    """Convert domain ModelProfile to protobuf ModelProfile."""
    from distensor.proto import mesh_pb2

    layer_profiles = []
    for _name, lp in profile.layer_breakdown.items():
        layer_profiles.append(
            mesh_pb2.LayerProfile(
                name=lp.name,
                params_count=lp.params,
                memory_bytes=lp.memory_bytes,
                compute_fraction=lp.estimated_flops / max(profile.estimated_flops_per_sample, 1),
            )
        )

    return mesh_pb2.ModelProfile(
        params_count=profile.total_params,
        memory_bytes=profile.param_memory_bytes,
        activation_memory_bytes=profile.estimated_activation_memory_bytes,
        estimated_tflops=profile.estimated_flops_per_sample / 1e12,
        num_layers=len(profile.layer_breakdown),
        layer_profiles=layer_profiles,
    )


def model_profile_from_proto(pb: "mesh_pb2.ModelProfile") -> "ModelProfile":
    """Convert protobuf ModelProfile to domain ModelProfile."""
    from distensor.mesh.types import LayerProfile, ModelProfile

    layer_breakdown = {}
    for lp in pb.layer_profiles:
        layer_breakdown[lp.name] = LayerProfile(
            name=lp.name,
            layer_type="unknown",
            params=lp.params_count,
            memory_bytes=lp.memory_bytes,
            estimated_flops=int(lp.compute_fraction * pb.estimated_tflops * 1e12),
        )

    return ModelProfile(
        total_params=pb.params_count,
        trainable_params=pb.params_count,  # Proto doesn't distinguish
        param_memory_bytes=pb.memory_bytes,
        estimated_activation_memory_bytes=pb.activation_memory_bytes,
        estimated_flops_per_sample=int(pb.estimated_tflops * 1e12),
        layer_breakdown=layer_breakdown,
        recommendations=[],
    )


def cost_estimate_from_proto(pb: "mesh_pb2.CostEstimate") -> "CostEstimate":
    """Convert protobuf CostEstimate to domain CostEstimate."""
    from datetime import timedelta

    from distensor.mesh.types import CostBreakdown, CostEstimate

    breakdown = CostBreakdown(
        compute_cost=pb.breakdown.get("compute", 0.0),
        network_cost=pb.breakdown.get("network", 0.0),
        storage_cost=pb.breakdown.get("storage", 0.0),
        overhead_cost=pb.breakdown.get("overhead", 0.0),
    )

    duration = timedelta(seconds=pb.estimated_duration.seconds if pb.estimated_duration else 0)

    return CostEstimate(
        total_cost=pb.total_cost,
        currency="USD",
        duration=duration,
        breakdown=breakdown,
        confidence=0.8,
        assumptions=["Estimate from server"],
    )
