"""Converters between Python dataclasses and protobuf messages."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from distensor.core.config import (
    JobConfig,
    ParallelConfig,
    Requirements,
)
from distensor.core.exceptions import CommunicationError, DisTensorError

if TYPE_CHECKING:
    from distensor.mesh.types import (
        Availability,
        CostEstimate,
        MeshInfo,
        ModelProfile,
    )
    from distensor.proto import (
        common_pb2,
        config_pb2,
        mesh_pb2,
        sync_pb2,
        training_pb2,
        worker_pb2,
    )
    from distensor.results.attribution import Attribution
    from distensor.results.diagnostics import Diagnostics, TensorStats
    from distensor.results.loss_result import LossResult
    from distensor.results.timing import StageTiming, Timing
    from distensor.sync.groups import WorkerPosition


# --- Sync domain types ---


class SyncEventType(Enum):
    """Type of sync event."""

    UNSPECIFIED = "unspecified"
    TP_ALLREDUCE = "tp_allreduce"
    PP_SEND = "pp_send"
    PP_RECV = "pp_recv"
    DP_ALLREDUCE = "dp_allreduce"
    TP_ALLGATHER = "tp_allgather"
    DP_ALLGATHER = "dp_allgather"
    REDUCE_SCATTER = "reduce_scatter"


class SyncPhase(Enum):
    """Phase of computation."""

    UNSPECIFIED = "unspecified"
    FORWARD = "forward"
    BACKWARD = "backward"


@dataclass
class SyncEvent:
    """Domain representation of a sync event for observability.

    Attributes:
        timestamp: When the event occurred
        event_type: Type of sync operation
        worker_id: Worker that reported this event
        tensor_size_bytes: Size of tensor involved
        duration_ms: Duration in milliseconds
        participants: Workers participating in this sync
        sync_id: Unique ID for correlating events
        phase: Forward or backward pass
        micro_batch_id: Micro-batch identifier
        source_worker: Worker that initiated/sent (optional)
        target_worker: Worker that received (optional)
        source_position: 4D position of source worker (optional)
        target_position: 4D position of target worker (optional)
        operation_desc: Human-readable description
    """

    timestamp: datetime
    event_type: SyncEventType
    worker_id: str
    tensor_size_bytes: int = 0
    duration_ms: float = 0.0
    participants: list[str] = field(default_factory=list)
    sync_id: str = ""
    phase: SyncPhase = SyncPhase.UNSPECIFIED
    micro_batch_id: int = 0
    source_worker: str | None = None
    target_worker: str | None = None
    source_position: "WorkerPosition | None" = None
    target_position: "WorkerPosition | None" = None
    operation_desc: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "worker_id": self.worker_id,
            "tensor_size_bytes": self.tensor_size_bytes,
            "duration_ms": self.duration_ms,
            "participants": self.participants,
            "sync_id": self.sync_id,
            "phase": self.phase.value,
            "micro_batch_id": self.micro_batch_id,
            "source_worker": self.source_worker,
            "target_worker": self.target_worker,
            "source_position": self.source_position.to_dict() if self.source_position else None,
            "target_position": self.target_position.to_dict() if self.target_position else None,
            "operation_desc": self.operation_desc,
        }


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
    try:
        return ParallelConfig(
            data_parallel=pb.data_parallel or 1,
            tensor_parallel=pb.tensor_parallel or 1,
            pipeline_parallel=pb.pipeline_parallel or 1,
            sequence_parallel=pb.sequence_parallel or 1,
            allreduce_op=pb.allreduce_op or "ring",
        )
    except (AttributeError, ValueError, KeyError) as e:
        raise CommunicationError(
            f"Failed to convert ParallelConfig from proto: {e}",
            {"proto_type": type(pb).__name__},
        ) from e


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
    try:
        return Requirements(
            min_gpu_memory_gb=pb.min_gpu_memory_gb if pb.min_gpu_memory_gb > 0 else None,
            gpu_types=list(pb.gpu_types) if pb.gpu_types else None,
            regions=list(pb.regions) if pb.regions else None,
            max_workers=pb.max_workers if pb.max_workers > 0 else None,
        )
    except (AttributeError, ValueError, KeyError) as e:
        raise CommunicationError(
            f"Failed to convert Requirements from proto: {e}",
            {"proto_type": type(pb).__name__},
        ) from e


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
    try:
        return JobConfig(
            timeout_hours=pb.timeout_hours or 24.0,
            packages=list(pb.packages),
            environment=dict(pb.environment),
        )
    except (AttributeError, ValueError, KeyError) as e:
        raise CommunicationError(
            f"Failed to convert JobConfig from proto: {e}",
            {"proto_type": type(pb).__name__},
        ) from e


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


# --- Results type converters ---


def stage_timing_to_proto(st: "StageTiming") -> "training_pb2.StageTiming":
    """Convert domain StageTiming to protobuf StageTiming."""
    from distensor.proto import training_pb2

    return training_pb2.StageTiming(
        forward_ms=st.forward_ms,
        backward_ms=st.backward_ms,
        wait_ms=st.waiting_ms,
        compute_ms=st.compute_ms,
    )


def stage_timing_from_proto(pb: "training_pb2.StageTiming") -> "StageTiming":
    """Convert protobuf StageTiming to domain StageTiming."""
    from distensor.results.timing import StageTiming

    return StageTiming(
        forward_ms=pb.forward_ms,
        backward_ms=pb.backward_ms,
        waiting_ms=pb.wait_ms,
    )


def timing_to_proto(timing: "Timing") -> "training_pb2.Timing":
    """Convert domain Timing to protobuf Timing."""
    from distensor.proto import training_pb2

    stage_timings = {}
    for stage_id, st in timing.stage_times.items():
        stage_timings[stage_id] = stage_timing_to_proto(st)

    return training_pb2.Timing(
        total_ms=timing.total_ms,
        forward_ms=timing.forward_ms,
        backward_ms=timing.backward_ms,
        comm_ms=timing.communication_ms,
        stage_timings=stage_timings,
    )


def timing_from_proto(pb: "training_pb2.Timing") -> "Timing":
    """Convert protobuf Timing to domain Timing."""
    from distensor.results.timing import StageTiming, Timing

    stage_times = {}
    for stage_id, st_pb in pb.stage_timings.items():
        stage_times[stage_id] = StageTiming(
            forward_ms=st_pb.forward_ms,
            backward_ms=st_pb.backward_ms,
            waiting_ms=st_pb.wait_ms,
        )

    return Timing(
        total_ms=pb.total_ms,
        forward_ms=pb.forward_ms,
        backward_ms=pb.backward_ms,
        communication_ms=pb.comm_ms,
        stage_times=stage_times,
    )


def attribution_to_proto(attr: "Attribution") -> "training_pb2.Attribution":
    """Convert domain Attribution to protobuf Attribution."""
    from distensor.proto import common_pb2, training_pb2

    workers_by_stage = {}
    for stage_id, workers in attr.workers_by_stage.items():
        worker_list = training_pb2.WorkerList(
            workers=[common_pb2.WorkerId(uuid=w) for w in workers]
        )
        workers_by_stage[stage_id] = worker_list

    return training_pb2.Attribution(
        dp_replicas_used=list(attr.dp_replicas_used),
        workers_by_stage=workers_by_stage,
        stage_forward_times_ms=dict(attr.stage_forward_times_ms),
        stage_backward_times_ms=dict(attr.stage_backward_times_ms),
    )


def attribution_from_proto(pb: "training_pb2.Attribution") -> "Attribution":
    """Convert protobuf Attribution to domain Attribution."""
    from distensor.results.attribution import Attribution

    workers_by_stage = {}
    for stage_id, worker_list in pb.workers_by_stage.items():
        workers_by_stage[stage_id] = tuple(w.uuid for w in worker_list.workers)

    return Attribution(
        dp_replicas_used=tuple(pb.dp_replicas_used),
        workers_by_stage=workers_by_stage,
        stage_forward_times_ms=dict(pb.stage_forward_times_ms),
        stage_backward_times_ms=dict(pb.stage_backward_times_ms),
    )


def loss_result_to_proto(result: "LossResult") -> "training_pb2.LossResult":
    """Convert domain LossResult to protobuf LossResult."""
    from distensor.proto import training_pb2

    return training_pb2.LossResult(
        loss=result.loss,
        gradient_norm=result.gradient_norm,
        micro_batch_losses=list(result.micro_batch_losses),
        attribution=attribution_to_proto(result.attribution),
        timing=timing_to_proto(result.timing),
        success=result.is_valid(),
    )


def loss_result_from_proto(pb: "training_pb2.LossResult", step: int = 0) -> "LossResult":
    """Convert protobuf LossResult to domain LossResult."""
    from distensor.results.loss_result import LossResult

    return LossResult(
        loss=pb.loss,
        gradient_norm=pb.gradient_norm,
        step=step,
        micro_batch_losses=tuple(pb.micro_batch_losses),
        attribution=attribution_from_proto(pb.attribution) if pb.attribution else None,
        timing=timing_from_proto(pb.timing) if pb.timing else None,
    )


def tensor_stats_to_proto(stats: "TensorStats") -> "training_pb2.GradientInfo":
    """Convert domain TensorStats to protobuf GradientInfo (compatible format)."""
    from distensor.proto import training_pb2

    return training_pb2.GradientInfo(
        mean=stats.mean,
        std=stats.std,
        min=stats.min,
        max=stats.max,
        has_nan=stats.num_nan > 0,
        has_inf=stats.num_inf > 0,
    )


def tensor_stats_from_gradient_info(pb: "training_pb2.GradientInfo") -> "TensorStats":
    """Convert protobuf GradientInfo to domain TensorStats."""
    from distensor.results.diagnostics import TensorStats

    return TensorStats(
        mean=pb.mean,
        std=pb.std,
        min=pb.min,
        max=pb.max,
        num_nan=1 if pb.has_nan else 0,
        num_inf=1 if pb.has_inf else 0,
    )


def diagnostics_to_proto(diag: "Diagnostics") -> "training_pb2.Diagnostics":
    """Convert domain Diagnostics to protobuf Diagnostics."""
    from distensor.proto import training_pb2

    gradients = []
    for name, stats in diag.gradient_stats.items():
        gradients.append(
            training_pb2.GradientInfo(
                layer_name=name,
                mean=stats.mean,
                std=stats.std,
                min=stats.min,
                max=stats.max,
                has_nan=stats.num_nan > 0,
                has_inf=stats.num_inf > 0,
            )
        )

    activations = []
    for name, stats in diag.activation_stats.items():
        activations.append(
            training_pb2.ActivationInfo(
                layer_name=name,
                mean=stats.mean,
                std=stats.std,
                min=stats.min,
                max=stats.max,
            )
        )

    weights = []
    for name, stats in diag.weight_stats.items():
        weights.append(
            training_pb2.WeightInfo(
                layer_name=name,
                mean=stats.mean,
                std=stats.std,
                min=stats.min,
                max=stats.max,
            )
        )

    memory = None
    if diag.memory_snapshot:
        memory = training_pb2.MemoryInfo(
            allocated_bytes=diag.memory_snapshot.allocated_bytes,
            reserved_bytes=diag.memory_snapshot.reserved_bytes,
            peak_allocated_bytes=diag.memory_snapshot.peak_allocated_bytes,
            by_category=dict(diag.memory_snapshot.by_category),
        )

    return training_pb2.Diagnostics(
        gradients=gradients,
        activations=activations,
        weights=weights,
        memory=memory,
    )


def diagnostics_from_proto(pb: "training_pb2.Diagnostics") -> "Diagnostics":
    """Convert protobuf Diagnostics to domain Diagnostics."""
    from distensor.results.diagnostics import Diagnostics, MemorySnapshot, TensorStats

    gradient_stats = {}
    for g in pb.gradients:
        gradient_stats[g.layer_name] = TensorStats(
            mean=g.mean,
            std=g.std,
            min=g.min,
            max=g.max,
            num_nan=1 if g.has_nan else 0,
            num_inf=1 if g.has_inf else 0,
        )

    activation_stats = {}
    for a in pb.activations:
        activation_stats[a.layer_name] = TensorStats(
            mean=a.mean,
            std=a.std,
            min=a.min,
            max=a.max,
        )

    weight_stats = {}
    for w in pb.weights:
        weight_stats[w.layer_name] = TensorStats(
            mean=w.mean,
            std=w.std,
            min=w.min,
            max=w.max,
        )

    memory_snapshot = None
    if pb.memory:
        memory_snapshot = MemorySnapshot(
            allocated_bytes=pb.memory.allocated_bytes,
            reserved_bytes=pb.memory.reserved_bytes,
            peak_allocated_bytes=pb.memory.peak_allocated_bytes,
            by_category=dict(pb.memory.by_category),
        )

    return Diagnostics(
        gradient_stats=gradient_stats,
        activation_stats=activation_stats,
        weight_stats=weight_stats,
        memory_snapshot=memory_snapshot,
    )


# --- Sync type converters ---


def worker_position_to_proto(
    pos: "WorkerPosition",
    address: str = "",
    p2p_port: int = 0,
) -> "sync_pb2.SyncWorkerPosition":
    """Convert domain WorkerPosition to protobuf SyncWorkerPosition.

    Args:
        pos: Domain WorkerPosition
        address: Network address for P2P communication
        p2p_port: P2P port for direct communication

    Returns:
        Protobuf SyncWorkerPosition message
    """
    from distensor.proto import sync_pb2

    return sync_pb2.SyncWorkerPosition(
        worker_id=pos.worker_id,
        address=address or f"{pos.worker_id}:{p2p_port}",
        dp_rank=pos.dp_rank,
        tp_rank=pos.tp_rank,
        pp_stage=pos.pp_stage,
        p2p_port=p2p_port,
    )


def worker_position_from_proto(pb: "sync_pb2.SyncWorkerPosition") -> "WorkerPosition":
    """Convert protobuf SyncWorkerPosition to domain WorkerPosition.

    Args:
        pb: Protobuf SyncWorkerPosition message

    Returns:
        Domain WorkerPosition (note: address and p2p_port are not preserved)
    """
    from distensor.sync.groups import WorkerPosition

    return WorkerPosition(
        worker_id=pb.worker_id,
        dp_rank=pb.dp_rank,
        tp_rank=pb.tp_rank,
        pp_stage=pb.pp_stage,
    )


def parallelism_config_to_proto(cfg: ParallelConfig) -> "sync_pb2.ParallelismConfig":
    """Convert ParallelConfig to protobuf ParallelismConfig (sync version).

    Args:
        cfg: Domain ParallelConfig

    Returns:
        Protobuf ParallelismConfig message
    """
    from distensor.proto import sync_pb2

    return sync_pb2.ParallelismConfig(
        data_parallel=cfg.data_parallel,
        tensor_parallel=cfg.tensor_parallel,
        pipeline_parallel=cfg.pipeline_parallel,
    )


def parallelism_config_from_proto(pb: "sync_pb2.ParallelismConfig") -> ParallelConfig:
    """Convert protobuf ParallelismConfig to domain ParallelConfig.

    Args:
        pb: Protobuf ParallelismConfig message

    Returns:
        Domain ParallelConfig
    """
    return ParallelConfig(
        data_parallel=pb.data_parallel or 1,
        tensor_parallel=pb.tensor_parallel or 1,
        pipeline_parallel=pb.pipeline_parallel or 1,
    )


def sync_event_type_to_proto(event_type: SyncEventType) -> "sync_pb2.SyncEventType":
    """Convert domain SyncEventType to protobuf enum."""
    from distensor.proto import sync_pb2

    type_map = {
        SyncEventType.UNSPECIFIED: sync_pb2.SYNC_EVENT_TYPE_UNSPECIFIED,
        SyncEventType.TP_ALLREDUCE: sync_pb2.SYNC_EVENT_TYPE_TP_ALLREDUCE,
        SyncEventType.PP_SEND: sync_pb2.SYNC_EVENT_TYPE_PP_SEND,
        SyncEventType.PP_RECV: sync_pb2.SYNC_EVENT_TYPE_PP_RECV,
        SyncEventType.DP_ALLREDUCE: sync_pb2.SYNC_EVENT_TYPE_DP_ALLREDUCE,
        SyncEventType.TP_ALLGATHER: sync_pb2.SYNC_EVENT_TYPE_TP_ALLGATHER,
        SyncEventType.DP_ALLGATHER: sync_pb2.SYNC_EVENT_TYPE_DP_ALLGATHER,
        SyncEventType.REDUCE_SCATTER: sync_pb2.SYNC_EVENT_TYPE_REDUCE_SCATTER,
    }
    return type_map.get(event_type, sync_pb2.SYNC_EVENT_TYPE_UNSPECIFIED)


def sync_event_type_from_proto(pb: "sync_pb2.SyncEventType") -> SyncEventType:
    """Convert protobuf SyncEventType to domain enum."""
    from distensor.proto import sync_pb2

    type_map = {
        sync_pb2.SYNC_EVENT_TYPE_UNSPECIFIED: SyncEventType.UNSPECIFIED,
        sync_pb2.SYNC_EVENT_TYPE_TP_ALLREDUCE: SyncEventType.TP_ALLREDUCE,
        sync_pb2.SYNC_EVENT_TYPE_PP_SEND: SyncEventType.PP_SEND,
        sync_pb2.SYNC_EVENT_TYPE_PP_RECV: SyncEventType.PP_RECV,
        sync_pb2.SYNC_EVENT_TYPE_DP_ALLREDUCE: SyncEventType.DP_ALLREDUCE,
        sync_pb2.SYNC_EVENT_TYPE_TP_ALLGATHER: SyncEventType.TP_ALLGATHER,
        sync_pb2.SYNC_EVENT_TYPE_DP_ALLGATHER: SyncEventType.DP_ALLGATHER,
        sync_pb2.SYNC_EVENT_TYPE_REDUCE_SCATTER: SyncEventType.REDUCE_SCATTER,
    }
    return type_map.get(pb, SyncEventType.UNSPECIFIED)


def sync_phase_to_proto(phase: SyncPhase) -> "sync_pb2.SyncPhase":
    """Convert domain SyncPhase to protobuf enum."""
    from distensor.proto import sync_pb2

    phase_map = {
        SyncPhase.UNSPECIFIED: sync_pb2.SYNC_PHASE_UNSPECIFIED,
        SyncPhase.FORWARD: sync_pb2.SYNC_PHASE_FORWARD,
        SyncPhase.BACKWARD: sync_pb2.SYNC_PHASE_BACKWARD,
    }
    return phase_map.get(phase, sync_pb2.SYNC_PHASE_UNSPECIFIED)


def sync_phase_from_proto(pb: "sync_pb2.SyncPhase") -> SyncPhase:
    """Convert protobuf SyncPhase to domain enum."""
    from distensor.proto import sync_pb2

    phase_map = {
        sync_pb2.SYNC_PHASE_UNSPECIFIED: SyncPhase.UNSPECIFIED,
        sync_pb2.SYNC_PHASE_FORWARD: SyncPhase.FORWARD,
        sync_pb2.SYNC_PHASE_BACKWARD: SyncPhase.BACKWARD,
    }
    return phase_map.get(pb, SyncPhase.UNSPECIFIED)


def sync_event_to_proto(event: SyncEvent) -> "sync_pb2.SyncEvent":
    """Convert domain SyncEvent to protobuf SyncEvent.

    Args:
        event: Domain SyncEvent

    Returns:
        Protobuf SyncEvent message
    """
    from distensor.comm.messages import make_version_header
    from distensor.proto import common_pb2, sync_pb2

    # Convert timestamp
    ts_seconds = int(event.timestamp.timestamp())
    ts_nanos = int((event.timestamp.timestamp() % 1) * 1e9)

    # Convert duration (ms to seconds/nanos)
    duration_seconds = int(event.duration_ms / 1000)
    duration_nanos = int((event.duration_ms % 1000) * 1e6)

    return sync_pb2.SyncEvent(
        version=make_version_header(),
        timestamp=common_pb2.Timestamp(seconds=ts_seconds, nanos=ts_nanos),
        event_type=sync_event_type_to_proto(event.event_type),
        worker_id=event.worker_id,
        tensor_size_bytes=event.tensor_size_bytes,
        duration=common_pb2.Duration(seconds=duration_seconds, nanos=duration_nanos),
        participants=event.participants,
        sync_id=event.sync_id,
        phase=sync_phase_to_proto(event.phase),
        micro_batch_id=event.micro_batch_id,
        source_worker=event.source_worker or "",
        target_worker=event.target_worker or "",
        source_position=worker_position_to_proto(event.source_position)
        if event.source_position
        else None,
        target_position=worker_position_to_proto(event.target_position)
        if event.target_position
        else None,
        operation_desc=event.operation_desc,
    )


def sync_event_from_proto(pb: "sync_pb2.SyncEvent") -> SyncEvent:
    """Convert protobuf SyncEvent to domain SyncEvent.

    Args:
        pb: Protobuf SyncEvent message

    Returns:
        Domain SyncEvent
    """
    try:
        # Convert timestamp
        timestamp = datetime.fromtimestamp(pb.timestamp.seconds + pb.timestamp.nanos / 1e9)

        # Convert duration (seconds/nanos to ms)
        duration_ms = pb.duration.seconds * 1000 + pb.duration.nanos / 1e6

        return SyncEvent(
            timestamp=timestamp,
            event_type=sync_event_type_from_proto(pb.event_type),
            worker_id=pb.worker_id,
            tensor_size_bytes=pb.tensor_size_bytes,
            duration_ms=duration_ms,
            participants=list(pb.participants),
            sync_id=pb.sync_id,
            phase=sync_phase_from_proto(pb.phase),
            micro_batch_id=pb.micro_batch_id,
            source_worker=pb.source_worker or None,
            target_worker=pb.target_worker or None,
            source_position=worker_position_from_proto(pb.source_position)
            if pb.HasField("source_position")
            else None,
            target_position=worker_position_from_proto(pb.target_position)
            if pb.HasField("target_position")
            else None,
            operation_desc=pb.operation_desc,
        )
    except (AttributeError, ValueError, KeyError) as e:
        raise CommunicationError(
            f"Failed to convert SyncEvent from proto: {e}",
            {"proto_type": type(pb).__name__},
        ) from e


# --- TPSyncConfig converters ---


def tp_sync_config_to_proto(config: Any) -> "worker_pb2.TPSyncConfig":
    """Convert domain TPSyncConfig to protobuf TPSyncConfig.

    Args:
        config: Domain TPSyncConfig

    Returns:
        Protobuf TPSyncConfig message
    """
    from distensor.proto import worker_pb2

    return worker_pb2.TPSyncConfig(
        enabled=config.enabled,
        tp_rank=config.tp_rank,
        tp_degree=config.tp_degree,
        dp_rank=config.dp_rank,
        pp_stage=config.pp_stage,
        sync_point_patterns=config.sync_point_patterns,
        peer_endpoints=config.peer_endpoints,
    )


def tp_sync_config_from_proto(pb: "worker_pb2.TPSyncConfig") -> Any:
    """Convert protobuf TPSyncConfig to domain TPSyncConfig.

    Args:
        pb: Protobuf TPSyncConfig message

    Returns:
        Domain TPSyncConfig
    """
    from distensor.node.config import TPSyncConfig

    return TPSyncConfig(
        enabled=pb.enabled,
        tp_rank=pb.tp_rank,
        tp_degree=pb.tp_degree,
        dp_rank=pb.dp_rank,
        pp_stage=pb.pp_stage,
        sync_point_patterns=list(pb.sync_point_patterns),
        peer_endpoints=dict(pb.peer_endpoints),
    )
