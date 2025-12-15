"""Feasibility analysis for parallel configurations."""

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import SessionError
from distensor.core.modes import Mode
from distensor.core.session import get_session, is_initialized
from distensor.mesh.discovery import query_mesh
from distensor.mesh.profiling import estimate_training_memory
from distensor.mesh.types import FeasibilityReport, MeshInfo, ModelProfile

# Default GPU memory in GB for estimation
_DEFAULT_GPU_MEMORY_GB = 40.0

# Bytes per GB
_BYTES_PER_GB = 1024 * 1024 * 1024


def analyze_config_feasibility(
    model_profile: ModelProfile,
    parallel_config: ParallelConfig,
    stage_mapping: dict[int, list[str]] | None = None,
    available_gpu_memory_gb: float = _DEFAULT_GPU_MEMORY_GB,
) -> FeasibilityReport:
    """Analyze whether a parallel config is feasible with current mesh.

    Checks worker availability, memory requirements per stage, and
    network feasibility for the user's chosen configuration.

    Args:
        model_profile: Profile from profile_model()
        parallel_config: User's chosen parallelism config
        stage_mapping: Optional mapping of stage index to layer names
        available_gpu_memory_gb: GPU memory per worker in GB

    Returns:
        FeasibilityReport with analysis results

    Raises:
        SessionError: If session is not initialized

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>> profile = ds.profile_model(model)
        >>> config = ds.ParallelConfig(data_parallel=4, pipeline_parallel=2)
        >>> report = ds.analyze_config_feasibility(profile, config)
        >>> if report.feasible:
        ...     print("Configuration is feasible!")
    """
    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()
    workers_required = parallel_config.total_workers

    # Get mesh info
    mesh_info = query_mesh()
    workers_available = mesh_info.available_workers

    issues: list[str] = []
    warnings: list[str] = []

    # Check 1: Worker availability
    if workers_available < workers_required:
        issues.append(f"Need {workers_required} workers, only {workers_available} available")

    # Check 2: Memory feasibility per stage
    memory_per_stage = _estimate_memory_per_stage(model_profile, parallel_config, stage_mapping)
    memory_fits = True
    available_bytes = int(available_gpu_memory_gb * _BYTES_PER_GB)

    for stage_idx, memory_bytes in memory_per_stage.items():
        memory_gb = memory_bytes / _BYTES_PER_GB
        if memory_bytes > available_bytes:
            memory_fits = False
            issues.append(
                f"Stage {stage_idx} requires {memory_gb:.2f} GB, "
                f"exceeds available {available_gpu_memory_gb} GB"
            )
        elif memory_bytes > available_bytes * 0.9:
            warnings.append(
                f"Stage {stage_idx} uses {memory_gb:.2f} GB "
                f"({memory_bytes / available_bytes * 100:.1f}% of available)"
            )

    # Check 3: Tensor parallelism feasibility
    if parallel_config.tensor_parallel > 8:
        warnings.append(
            f"Tensor parallelism of {parallel_config.tensor_parallel} "
            "may have high communication overhead"
        )

    # Check 4: Pipeline parallelism feasibility
    if parallel_config.pipeline_parallel > 1:
        num_layers = len(model_profile.layer_breakdown)
        if parallel_config.pipeline_parallel > num_layers:
            issues.append(
                f"Pipeline parallelism ({parallel_config.pipeline_parallel}) "
                f"exceeds number of layers ({num_layers})"
            )

    # Estimate throughput (rough heuristic)
    estimated_throughput = _estimate_throughput(model_profile, parallel_config, mesh_info)

    # Estimate cost per hour
    estimated_cost = _estimate_hourly_cost(parallel_config, mesh_info)

    # Determine feasibility
    feasible = len(issues) == 0 and workers_available >= workers_required

    # Local modes are always feasible
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        feasible = True
        issues = []

    return FeasibilityReport(
        feasible=feasible,
        workers_required=workers_required,
        workers_available=workers_available,
        estimated_memory_per_stage={k: v / _BYTES_PER_GB for k, v in memory_per_stage.items()},
        memory_fits=memory_fits,
        estimated_throughput=estimated_throughput,
        estimated_cost_per_hour=estimated_cost,
        issues=issues,
        warnings=warnings,
    )


def _estimate_memory_per_stage(
    model_profile: ModelProfile,
    parallel_config: ParallelConfig,
    stage_mapping: dict[int, list[str]] | None = None,
) -> dict[int, int]:
    """Estimate memory per pipeline stage in bytes."""
    pp = parallel_config.pipeline_parallel
    tp = parallel_config.tensor_parallel

    if pp == 1:
        # No pipeline parallelism - single stage has all memory
        total_mem = estimate_training_memory(model_profile)
        return {0: total_mem["total"] // tp}

    if stage_mapping:
        # Use user-provided stage mapping
        result = {}
        for stage_idx, layer_names in stage_mapping.items():
            stage_mem = 0
            for name in layer_names:
                if name in model_profile.layer_breakdown:
                    layer = model_profile.layer_breakdown[name]
                    # Params + grads + optimizer state (3x) + activations (1x)
                    stage_mem += layer.memory_bytes * 4
            result[stage_idx] = stage_mem // tp
        return result

    # Estimate even split across stages
    total_mem = estimate_training_memory(model_profile)["total"]
    per_stage = total_mem // pp // tp
    return dict.fromkeys(range(pp), per_stage)


def _estimate_throughput(
    model_profile: ModelProfile,
    parallel_config: ParallelConfig,
    mesh_info: MeshInfo,  # noqa: ARG001
) -> float:
    """Estimate training throughput in samples/second."""
    # Base throughput: rough estimate from FLOPs and assumed GPU performance
    flops = model_profile.estimated_flops_per_sample
    if flops == 0:
        flops = model_profile.total_params * 6  # Rough: 6 FLOPs per param

    # Assume 100 TFLOPS effective performance per GPU
    tflops_per_gpu = 100.0
    flops_per_second = tflops_per_gpu * 1e12

    # Time per sample on single GPU
    time_per_sample = flops / flops_per_second

    # Data parallelism scales throughput
    dp_scaling = parallel_config.data_parallel

    # Pipeline and tensor parallelism have some overhead
    pp_efficiency = 0.9 if parallel_config.pipeline_parallel > 1 else 1.0
    tp_efficiency = 0.85 if parallel_config.tensor_parallel > 1 else 1.0

    samples_per_second = dp_scaling * pp_efficiency * tp_efficiency / time_per_sample
    return max(samples_per_second, 0.1)


def _estimate_hourly_cost(
    parallel_config: ParallelConfig,
    mesh_info: MeshInfo,
) -> float:
    """Estimate hourly cost in USD."""
    # Default cost per GPU-hour (varies by GPU type)
    cost_per_gpu_hour = 0.50

    # Adjust based on GPU types in mesh
    if "H100" in mesh_info.gpu_breakdown:
        cost_per_gpu_hour = 2.50
    elif "A100" in mesh_info.gpu_breakdown:
        cost_per_gpu_hour = 1.50
    elif "V100" in mesh_info.gpu_breakdown:
        cost_per_gpu_hour = 0.80

    total_gpus = parallel_config.total_workers
    return cost_per_gpu_hour * total_gpus
