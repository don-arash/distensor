"""Cost estimation for training jobs."""

from datetime import timedelta

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import MeshError, SessionError
from distensor.core.modes import Mode
from distensor.core.session import get_session, is_initialized
from distensor.mesh.discovery import query_mesh
from distensor.mesh.profiling import profile_model as _profile_model
from distensor.mesh.types import CostBreakdown, CostEstimate, ModelProfile

# Type checking import for nn.Module
try:
    from torch import nn
except ImportError:
    nn = None  # type: ignore[assignment, misc]

# Default GPU cost per hour in USD
_DEFAULT_GPU_COST_PER_HOUR = 0.50

# GPU-specific costs (USD per hour)
_GPU_COSTS = {
    "H100": 2.50,
    "A100": 1.50,
    "V100": 0.80,
    "T4": 0.35,
    "simulated": 0.00,
}


def estimate_cost(
    model: "nn.Module | ModelProfile",  # type: ignore[name-defined]
    parallel_config: ParallelConfig,
    num_steps: int,
    global_batch_size: int | None = None,
) -> CostEstimate:
    """Estimate the cost of a training job.

    Args:
        model: PyTorch model or ModelProfile from profile_model()
        parallel_config: Parallelism configuration
        num_steps: Number of training steps
        global_batch_size: Global batch size (optional, used for per-sample cost)

    Returns:
        CostEstimate with total cost and breakdown

    Raises:
        SessionError: If session is not initialized
        MeshError: If cost estimation fails

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>> config = ds.ParallelConfig(data_parallel=4)
        >>> estimate = ds.estimate_cost(model, config, num_steps=10000)
        >>> print(f"Estimated cost: ${estimate.total_cost:.2f}")
    """
    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()

    # Get model profile
    profile = model if isinstance(model, ModelProfile) else _profile_model(model)

    # Local modes return zero cost
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        return CostEstimate(
            total_cost=0.0,
            currency="USD",
            duration=timedelta(seconds=0),
            breakdown=CostBreakdown(),
            confidence=1.0,
            assumptions=["Local mode - no actual cost incurred"],
        )

    # For cloud modes, query mesh and compute cost
    return _estimate_cost_cloud(profile, parallel_config, num_steps, global_batch_size)


def _estimate_cost_cloud(
    profile: ModelProfile,
    parallel_config: ParallelConfig,
    num_steps: int,
    global_batch_size: int | None,
) -> CostEstimate:
    """Estimate cost for cloud execution."""
    assumptions: list[str] = []

    # Try to query mesh for GPU info
    try:
        mesh_info = query_mesh()
        gpu_types = list(mesh_info.gpu_breakdown.keys())
    except MeshError:
        gpu_types = ["A100"]
        assumptions.append("Assumed A100 GPUs (mesh query failed)")

    # Determine cost per GPU-hour
    cost_per_gpu_hour = _DEFAULT_GPU_COST_PER_HOUR
    for gpu_type in gpu_types:
        if gpu_type in _GPU_COSTS:
            cost_per_gpu_hour = _GPU_COSTS[gpu_type]
            break
    else:
        assumptions.append(f"Using default GPU cost: ${cost_per_gpu_hour}/hr")

    # Estimate time per step
    flops = profile.estimated_flops_per_sample
    if flops == 0:
        flops = profile.total_params * 6  # Rough: 6 FLOPs per param
        assumptions.append("Estimated FLOPs from parameter count")

    # Assume 100 TFLOPS effective performance per GPU
    tflops_per_gpu = 100.0
    flops_per_second = tflops_per_gpu * 1e12

    # Adjust for parallelism
    total_gpus = parallel_config.total_workers
    dp = parallel_config.data_parallel

    # Time per step (forward + backward)
    batch_flops = flops * (global_batch_size or dp)
    time_per_step = batch_flops * 3 / (flops_per_second * total_gpus)  # 3x for fwd+bwd

    # Total duration
    total_seconds = time_per_step * num_steps
    duration = timedelta(seconds=total_seconds)

    # Compute cost breakdown
    total_gpu_hours = total_gpus * total_seconds / 3600
    compute_cost = total_gpu_hours * cost_per_gpu_hour

    # Network cost estimate (rough: 5% of compute for data transfer)
    network_cost = compute_cost * 0.05
    if parallel_config.tensor_parallel > 1:
        network_cost *= 1.5  # TP has higher network overhead
        assumptions.append("Increased network cost for tensor parallelism")

    # Storage cost estimate (checkpoints)
    storage_cost = profile.param_memory_bytes / (1024**3) * 0.02  # ~$0.02/GB
    assumptions.append("Estimated checkpoint storage cost")

    # Platform overhead (10%)
    overhead_cost = (compute_cost + network_cost + storage_cost) * 0.10

    total_cost = compute_cost + network_cost + storage_cost + overhead_cost

    # Confidence based on assumptions
    confidence = max(0.5, 1.0 - len(assumptions) * 0.1)

    return CostEstimate(
        total_cost=total_cost,
        currency="USD",
        duration=duration,
        breakdown=CostBreakdown(
            compute_cost=compute_cost,
            network_cost=network_cost,
            storage_cost=storage_cost,
            overhead_cost=overhead_cost,
        ),
        confidence=confidence,
        assumptions=assumptions,
    )


def _estimate_cost_from_server(
    profile: ModelProfile,
    parallel_config: ParallelConfig,
    num_steps: int,
    global_batch_size: int | None,
) -> CostEstimate:
    """Query server for cost estimation."""
    from distensor.comm.converters import (
        cost_estimate_from_proto,
        model_profile_to_proto,
        parallel_config_to_proto,
    )
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.proto import EstimateCostRequest

    session = get_session()

    if session.mode == Mode.SANDBOX:
        endpoint = "localhost:50051"
    elif session.mode == Mode.PRODUCTION:
        endpoint = "api.distensor.dev:443"
    else:
        endpoint = "localhost:50051"

    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        request = EstimateCostRequest()
        request.model_profile.CopyFrom(model_profile_to_proto(profile))
        request.parallel_config.CopyFrom(parallel_config_to_proto(parallel_config))
        request.num_steps = num_steps
        if global_batch_size:
            request.global_batch_size = global_batch_size

        response = manager.mesh.estimate_cost(request)
        return cost_estimate_from_proto(response)
    except Exception as e:
        raise MeshError(f"Failed to estimate cost: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()
