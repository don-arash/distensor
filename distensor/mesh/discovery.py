"""Mesh discovery for querying available compute resources."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import MeshError, SessionError
from distensor.core.modes import Mode
from distensor.core.session import get_session, is_initialized
from distensor.mesh.cache import TTLCache, get_mesh_cache
from distensor.mesh.types import Availability, AvailabilityWindow, MeshInfo

if TYPE_CHECKING:
    from distensor.core.config import ParallelConfig, Requirements
    from distensor.hub.planner import BatchRecommendation, ModelSpecs, PlannerResult

# Cache key for mesh info
_MESH_CACHE_KEY = "mesh_info"

# Default endpoints by mode
_DEFAULT_SANDBOX_ENDPOINT = "localhost:50051"
_DEFAULT_CLOUD_ENDPOINT = "api.distensor.dev:443"


def _resolve_mesh_endpoint(mode: Mode) -> str:
    """Resolve the mesh endpoint based on mode and environment.

    For SANDBOX mode, uses DISTENSOR_HUB_ENDPOINT env var if set,
    otherwise falls back to localhost:50051.

    Args:
        mode: The current execution mode.

    Returns:
        The gRPC endpoint string.
    """
    if mode == Mode.SANDBOX:
        return os.environ.get("DISTENSOR_HUB_ENDPOINT", _DEFAULT_SANDBOX_ENDPOINT)
    if mode == Mode.CLOUD:
        return os.environ.get("DISTENSOR_HUB_ENDPOINT", _DEFAULT_CLOUD_ENDPOINT)
    # LOCAL_WORKERS and fallback
    return os.environ.get("DISTENSOR_HUB_ENDPOINT", _DEFAULT_SANDBOX_ENDPOINT)


def _get_simulated_mesh_info() -> MeshInfo:
    """Return simulated mesh info for local modes."""
    return MeshInfo(
        total_workers=8,
        available_workers=8,
        gpu_breakdown={"simulated": 8},
        region_breakdown={"local": 8},
        availability_windows=[
            AvailabilityWindow(
                start_time=datetime.now(),
                end_time=datetime.now(),
                expected_workers=8,
                confidence=1.0,
            )
        ],
        queried_at=datetime.now(),
    )


def _query_mesh_from_server(requirements: Requirements | None = None) -> MeshInfo:
    """Query mesh info from the server via gRPC."""
    from distensor.comm.converters import mesh_info_from_proto
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.proto import QueryMeshRequest

    session = get_session()
    endpoint = _resolve_mesh_endpoint(session.mode)

    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        request = QueryMeshRequest()
        if requirements:
            request.filter.gpu_types.extend(requirements.gpu_types or [])
            if requirements.min_gpu_memory_gb:
                request.filter.min_gpu_memory_gb = requirements.min_gpu_memory_gb
            request.filter.regions.extend(requirements.regions or [])

        response = manager.mesh.query_mesh(request)
        return mesh_info_from_proto(response)
    except Exception as e:
        raise MeshError(f"Failed to query mesh: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()


def query_mesh(
    requirements: Requirements | None = None,
    force_refresh: bool = False,
) -> MeshInfo:
    """Query available compute resources in the mesh.

    Args:
        requirements: Optional filter requirements
        force_refresh: Bypass cache and query fresh data

    Returns:
        MeshInfo with current mesh state

    Raises:
        SessionError: If session is not initialized
        MeshError: If mesh query fails

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>> mesh = ds.query_mesh()
        >>> print(f"Available workers: {mesh.available_workers}")
    """
    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()
    cache: TTLCache[MeshInfo] = get_mesh_cache()

    # Check cache unless force refresh
    if not force_refresh:
        cached = cache.get(_MESH_CACHE_KEY)
        if cached is not None:
            return cached

    # Mode-specific behavior
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        info = _get_simulated_mesh_info()
    elif session.mode == Mode.LOCAL_WORKERS:
        # Query actual local workers
        info = _query_mesh_from_server(requirements)
    else:
        # Sandbox / Production - query server
        info = _query_mesh_from_server(requirements)

    # Cache the result
    cache.set(_MESH_CACHE_KEY, info)
    return info


def check_availability(
    parallel_config: ParallelConfig,
    requirements: Requirements | None = None,
) -> Availability:
    """Check if a parallel configuration can be satisfied.

    This is a real-time check that doesn't use caching and provides
    actionable feedback on issues.

    Args:
        parallel_config: User's chosen parallelism config
        requirements: Optional resource requirements

    Returns:
        Availability with feasibility info

    Raises:
        SessionError: If session is not initialized
        MeshError: If availability check fails

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>> config = ds.ParallelConfig(data_parallel=4, pipeline_parallel=2)
        >>> avail = ds.check_availability(config)
        >>> if avail.feasible:
        ...     print("Config is achievable!")
    """
    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()
    workers_required = parallel_config.total_workers

    # Local modes always return feasible
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        return Availability(
            feasible=True,
            workers_available=8,
            workers_required=workers_required,
            estimated_start_time=datetime.now(),
            estimated_wait_minutes=0,
            issues=[],
            confidence=1.0,
        )

    # Query server for real availability
    return _check_availability_from_server(parallel_config, requirements)


def _check_availability_from_server(
    parallel_config: ParallelConfig,
    requirements: Requirements | None = None,
) -> Availability:
    """Check availability via gRPC."""
    from distensor.comm.converters import (
        availability_from_proto,
        parallel_config_to_proto,
        requirements_to_proto,
    )
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.proto import CheckAvailabilityRequest

    session = get_session()
    endpoint = _resolve_mesh_endpoint(session.mode)

    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        request = CheckAvailabilityRequest()
        request.parallel_config.CopyFrom(parallel_config_to_proto(parallel_config))
        if requirements:
            request.requirements.CopyFrom(requirements_to_proto(requirements))

        response = manager.mesh.check_availability(request)
        return availability_from_proto(response, parallel_config.total_workers)
    except Exception as e:
        raise MeshError(f"Failed to check availability: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()


def plan_parallelism(
    model_specs: ModelSpecs,
    target_global_batch: int | None = None,
    min_tp_degree: int = 1,
    min_pp_degree: int = 1,
    max_tp_degree: int | None = None,
    max_pp_degree: int | None = None,
    *,
    compute_backends: list[str] | None = None,
    regions: list[str] | None = None,
    min_gpu_memory_gb: float | None = None,
    limit: int = 0,
) -> PlannerResult:
    """Plan parallelism configuration from available mesh workers.

    Queries the hub for registered workers and uses the planner to derive
    an optimal DP/TP/PP configuration based on worker capabilities and
    model specifications.

    The planner:
    - Queries only matching workers (filtered by constraints)
    - Prefers homogeneous TP/PP groups (e.g., H100s together)
    - Estimates memory per rank based on model specs
    - Recommends achievable batch sizes

    Args:
        model_specs: Model specifications for memory estimation.
        target_global_batch: Optional target global batch size.
        min_tp_degree: Minimum tensor parallel degree.
        min_pp_degree: Minimum pipeline parallel degree.
        max_tp_degree: Maximum tensor parallel degree.
        max_pp_degree: Maximum pipeline parallel degree.
        compute_backends: Filter by compute backends (e.g., ["cuda"]).
        regions: Filter by regions (e.g., ["us-west-2"]).
        min_gpu_memory_gb: Minimum GPU memory per worker.
        limit: Max workers to consider (0 = all matching).

    Returns:
        PlannerResult with derived configuration, placement, and batch recommendation.

    Raises:
        SessionError: If session is not initialized.
        MeshError: If mesh query fails or no workers available.
        ConfigurationError: If no feasible configuration exists.

    Example:
        >>> import distensor as ds
        >>> from distensor.hub.planner import ModelSpecs
        >>> ds.init(mode="sandbox", api_key="...")
        >>> model_specs = ModelSpecs(
        ...     num_params=1_000_000_000,
        ...     dtype="bf16",
        ...     optimizer_strategy="dp",
        ... )
        >>> result = ds.plan_parallelism(
        ...     model_specs,
        ...     target_global_batch=64,
        ...     compute_backends=["cuda"],
        ...     min_gpu_memory_gb=40.0,
        ... )
        >>> print(f"Derived: DP={result.parallel_config.data_parallel}")
    """
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.hub.config import NodeInfo
    from distensor.hub.planner import plan_parallelism as _plan_parallelism
    from distensor.proto import ListNodesRequest

    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()

    # Local modes return simulated result
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        # Create simulated nodes
        nodes = [
            NodeInfo(
                node_id=f"simulated_{i}",
                endpoint=f"localhost:{50052 + i}",
                gpu_type="simulated",
                gpu_memory_gb=80.0,
                compute_backend="cuda",
            )
            for i in range(8)
        ]
        return _plan_parallelism(
            nodes=nodes,
            model_specs=model_specs,
            target_global_batch=target_global_batch,
            min_tp_degree=min_tp_degree,
            min_pp_degree=min_pp_degree,
            max_tp_degree=max_tp_degree,
            max_pp_degree=max_pp_degree,
        )

    # Query real nodes from hub with filters
    endpoint = _resolve_mesh_endpoint(session.mode)
    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        # Build request with filters for scaled querying
        request = ListNodesRequest(
            limit=limit,
            compute_backends=compute_backends or [],
            regions=regions or [],
            min_gpu_memory_gb=min_gpu_memory_gb or 0.0,
            status="idle",  # Only idle workers for planning
        )
        response = manager.mesh.list_nodes(request)
        nodes: list[NodeInfo] = []

        for node in response.nodes:
            nodes.append(
                NodeInfo(
                    node_id=node.node_id,
                    endpoint=node.endpoint,
                    p2p_endpoint=getattr(node, "p2p_endpoint", ""),
                    gpu_type=node.gpu_type or "unknown",
                    gpu_memory_gb=float(node.gpu_memory_gb or 16.0),
                    compute_backend=node.compute_backend or "cpu",
                    region=node.region or "unknown",
                )
            )

        if not nodes:
            raise MeshError(
                "No workers available in mesh",
                {"endpoint": endpoint, "workers": 0},
            )

        return _plan_parallelism(
            nodes=nodes,
            model_specs=model_specs,
            target_global_batch=target_global_batch,
            min_tp_degree=min_tp_degree,
            min_pp_degree=min_pp_degree,
            max_tp_degree=max_tp_degree,
            max_pp_degree=max_pp_degree,
        )
    except MeshError:
        raise
    except Exception as e:
        raise MeshError(f"Failed to plan parallelism: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()


@dataclass
class AllocationConstraints:
    """Constraints for requesting worker allocation.

    This is the scalable path for millions of workers - the Hub matches
    workers based on constraints rather than loading all workers client-side.

    Attributes:
        worker_count: Number of workers needed.
        compute_backends: Acceptable backends (e.g., ["cuda", "mps"]).
        regions: Acceptable regions (e.g., ["us-west-2", "eu-west-1"]).
        min_gpu_memory_gb: Minimum GPU memory per worker.
        min_trust_score: Minimum trust score (0.0-1.0).
        lease_duration_seconds: Lease TTL (default 3600).
        tp_degree: Desired tensor parallel degree (for rank assignment).
        pp_degree: Desired pipeline parallel degree (for rank assignment).
    """

    worker_count: int = 1
    compute_backends: list[str] | None = None
    regions: list[str] | None = None
    min_gpu_memory_gb: float | None = None
    min_trust_score: float = 0.5
    lease_duration_seconds: int = 3600
    tp_degree: int = 1
    pp_degree: int = 1


@dataclass
class AllocatedWorker:
    """Information about an allocated worker."""

    allocation_id: str
    node_id: str
    endpoint: str
    p2p_endpoint: str
    public_endpoint: str
    gpu_type: str
    gpu_memory_gb: float
    compute_backend: str
    region: str
    dp_rank: int
    tp_rank: int
    pp_rank: int
    lease_expires_at: float


@dataclass
class AllocationResult:
    """Result of a worker allocation request."""

    success: bool
    run_id: str
    workers: list[AllocatedWorker]
    requested_count: int
    allocated_count: int
    error: str | None = None


def request_allocation(
    run_id: str,
    constraints: AllocationConstraints,
) -> AllocationResult:
    """Request worker allocation from the mesh.

    This is the scalable path for large meshes (millions of workers).
    Instead of loading all workers and planning locally, this asks the
    Hub to match workers based on constraints.

    The Hub:
    - Queries only matching workers from indexed storage
    - Assigns ranks based on TP/PP degree hints
    - Marks workers as busy and returns lease info

    Args:
        run_id: Unique identifier for this training run.
        constraints: Allocation constraints (worker count, GPU requirements, etc.).

    Returns:
        AllocationResult with allocated workers and their assigned ranks.

    Raises:
        SessionError: If session is not initialized.
        MeshError: If allocation fails.

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>> constraints = ds.AllocationConstraints(
        ...     worker_count=8,
        ...     compute_backends=["cuda"],
        ...     min_gpu_memory_gb=40.0,
        ...     tp_degree=2,
        ...     pp_degree=2,
        ... )
        >>> result = ds.request_allocation("my-run-123", constraints)
        >>> for w in result.workers:
        ...     print(f"{w.node_id}: DP={w.dp_rank}, TP={w.tp_rank}, PP={w.pp_rank}")
    """
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.proto import AllocationConstraints as ProtoConstraints
    from distensor.proto import RequestAllocationRequest

    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()

    # Local modes return simulated result
    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        workers = [
            AllocatedWorker(
                allocation_id=f"{run_id}:simulated_{i}",
                node_id=f"simulated_{i}",
                endpoint=f"localhost:{50052 + i}",
                p2p_endpoint=f"localhost:{60052 + i}",
                gpu_type="simulated",
                gpu_memory_gb=80.0,
                compute_backend="cuda",
                region="local",
                dp_rank=i // (constraints.tp_degree * constraints.pp_degree),
                tp_rank=(i % (constraints.tp_degree * constraints.pp_degree))
                % constraints.tp_degree,
                pp_rank=(i % (constraints.tp_degree * constraints.pp_degree))
                // constraints.tp_degree,
                lease_expires_at=datetime.now().timestamp() + constraints.lease_duration_seconds,
            )
            for i in range(constraints.worker_count)
        ]
        return AllocationResult(
            success=True,
            run_id=run_id,
            workers=workers,
            requested_count=constraints.worker_count,
            allocated_count=len(workers),
        )

    endpoint = _resolve_mesh_endpoint(session.mode)
    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        proto_constraints = ProtoConstraints(
            worker_count=constraints.worker_count,
            compute_backends=constraints.compute_backends or [],
            regions=constraints.regions or [],
            min_gpu_memory_gb=constraints.min_gpu_memory_gb or 0.0,
            min_trust_score=constraints.min_trust_score,
            lease_duration_seconds=constraints.lease_duration_seconds,
            tp_degree=constraints.tp_degree,
            pp_degree=constraints.pp_degree,
        )

        request = RequestAllocationRequest(
            run_id=run_id,
            constraints=proto_constraints,
        )

        response = manager.mesh.RequestAllocation(request)

        workers = [
            AllocatedWorker(
                allocation_id=w.allocation_id,
                node_id=w.node_id,
                endpoint=w.endpoint,
                p2p_endpoint=w.p2p_endpoint,
                gpu_type=w.gpu_type,
                gpu_memory_gb=float(w.gpu_memory_gb),
                compute_backend=w.compute_backend,
                region=w.region,
                dp_rank=w.dp_rank,
                tp_rank=w.tp_rank,
                pp_rank=w.pp_rank,
                lease_expires_at=float(w.lease_expires_at),
            )
            for w in response.workers
        ]

        return AllocationResult(
            success=response.success,
            run_id=response.run_id,
            workers=workers,
            requested_count=response.requested_count,
            allocated_count=response.allocated_count,
            error=response.error.message if response.error and response.error.message else None,
        )
    except Exception as e:
        raise MeshError(f"Failed to request allocation: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()


def release_allocation(
    run_id: str,
    allocation_ids: list[str] | None = None,
) -> int:
    """Release worker allocations.

    Args:
        run_id: Run ID for the allocations.
        allocation_ids: Specific allocation IDs to release (None = all for run).

    Returns:
        Number of released allocations.

    Raises:
        SessionError: If session is not initialized.
        MeshError: If release fails.
    """
    from distensor.comm.grpc_client import ClientConfig, ClientManager
    from distensor.proto import ReleaseAllocationRequest

    if not is_initialized():
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )

    session = get_session()

    if session.mode in (Mode.LOCAL, Mode.LOCAL_DISTRIBUTED):
        return len(allocation_ids) if allocation_ids else 0

    endpoint = _resolve_mesh_endpoint(session.mode)
    config = ClientConfig(endpoint=endpoint, insecure=session.mode == Mode.SANDBOX)
    manager = ClientManager(config=config)

    try:
        request = ReleaseAllocationRequest(
            run_id=run_id,
            allocation_ids=allocation_ids or [],
        )

        response = manager.mesh.ReleaseAllocation(request)
        return response.released_count
    except Exception as e:
        raise MeshError(f"Failed to release allocation: {e}", {"endpoint": endpoint}) from e
    finally:
        manager.close()


@dataclass
class TrainingAllocation:
    """Complete training allocation from model specs.

    Contains everything needed to start distributed training:
    - Derived parallelism configuration
    - Allocated workers with assigned ranks
    - Batch sizing recommendations
    """

    planner_result: PlannerResult
    allocation_result: AllocationResult
    run_id: str

    @property
    def parallel_config(self) -> ParallelConfig:
        """The derived parallel configuration."""
        return self.planner_result.parallel_config

    @property
    def workers(self) -> list[AllocatedWorker]:
        """Allocated workers with assigned ranks."""
        return self.allocation_result.workers

    @property
    def batch_recommendation(self) -> BatchRecommendation:
        """Recommended batch sizing."""
        return self.planner_result.batch_recommendation

    @property
    def memory_per_rank_gb(self) -> float:
        """Estimated memory per rank in GB."""
        return self.planner_result.memory_per_rank_gb

    def worker_endpoints(self) -> list[str]:
        """Get worker endpoints in rank order."""
        # Sort by (dp_rank, pp_rank, tp_rank) for consistent ordering
        sorted_workers = sorted(
            self.workers,
            key=lambda w: (w.dp_rank, w.pp_rank, w.tp_rank),
        )
        return [w.endpoint for w in sorted_workers]


def plan_and_allocate(
    run_id: str,
    model_specs: ModelSpecs,
    *,
    target_global_batch: int | None = None,
    compute_backends: list[str] | None = None,
    regions: list[str] | None = None,
    min_tp_degree: int = 1,
    min_pp_degree: int = 1,
    max_tp_degree: int | None = None,
    max_pp_degree: int | None = None,
    memory_headroom: float = 1.2,
    lease_duration_seconds: int = 3600,
) -> TrainingAllocation:
    """Plan parallelism and allocate workers in one call.

    This is the recommended path for production training:
    1. Derives optimal DP/TP/PP from model specs
    2. Calculates memory requirements per rank
    3. Allocates matching workers from the mesh

    The constraints for allocation are derived automatically from
    the planner result - you only need to specify the model.

    Args:
        run_id: Unique identifier for this training run.
        model_specs: Model specifications (params, dtype, optimizer strategy).
        target_global_batch: Optional target global batch size.
        compute_backends: Acceptable backends (None = any).
        regions: Acceptable regions (None = any).
        min_tp_degree: Minimum tensor parallel degree.
        min_pp_degree: Minimum pipeline parallel degree.
        max_tp_degree: Maximum tensor parallel degree.
        max_pp_degree: Maximum pipeline parallel degree.
        memory_headroom: Multiplier for memory requirement (default 1.2 = 20% headroom).
        lease_duration_seconds: Worker lease TTL.

    Returns:
        TrainingAllocation with config, workers, and batch recommendations.

    Raises:
        SessionError: If session is not initialized.
        MeshError: If mesh query or allocation fails.
        ConfigurationError: If no feasible configuration exists.

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="sandbox", api_key="...")
        >>>
        >>> # Define your model
        >>> model_specs = ds.ModelSpecs(
        ...     num_params=7_000_000_000,  # 7B model
        ...     dtype="bf16",
        ...     optimizer_strategy="zero3",
        ... )
        >>>
        >>> # Plan and allocate in one call
        >>> alloc = ds.plan_and_allocate(
        ...     run_id="training-job-123",
        ...     model_specs=model_specs,
        ...     target_global_batch=128,
        ...     compute_backends=["cuda"],
        ... )
        >>>
        >>> # Everything you need for training:
        >>> print(f"Config: DP={alloc.parallel_config.data_parallel}")
        >>> print(f"Workers: {len(alloc.workers)}")
        >>> print(f"Batch: micro={alloc.batch_recommendation.micro_batch_size}")
        >>> for w in alloc.workers:
        ...     print(f"  {w.node_id} @ {w.endpoint}")
    """
    # Step 1: Plan parallelism from model specs
    planner_result = plan_parallelism(
        model_specs=model_specs,
        target_global_batch=target_global_batch,
        min_tp_degree=min_tp_degree,
        min_pp_degree=min_pp_degree,
        max_tp_degree=max_tp_degree,
        max_pp_degree=max_pp_degree,
        compute_backends=compute_backends,
        regions=regions,
        min_gpu_memory_gb=None,  # Will be derived in step 2
    )

    # Step 2: Build allocation constraints from planner result
    constraints_dict = planner_result.to_allocation_constraints(
        compute_backends=compute_backends,
        regions=regions,
        memory_headroom=memory_headroom,
        lease_duration_seconds=lease_duration_seconds,
    )
    constraints = AllocationConstraints(**constraints_dict)

    # Step 3: Request allocation with derived constraints
    allocation_result = request_allocation(run_id, constraints)

    if not allocation_result.success:
        raise MeshError(
            f"Allocation failed: {allocation_result.error}",
            {
                "run_id": run_id,
                "requested": allocation_result.requested_count,
                "allocated": allocation_result.allocated_count,
            },
        )

    return TrainingAllocation(
        planner_result=planner_result,
        allocation_result=allocation_result,
        run_id=run_id,
    )
