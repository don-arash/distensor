"""Mesh discovery for querying available compute resources."""

import os
from datetime import datetime

from distensor.core.config import ParallelConfig, Requirements
from distensor.core.exceptions import MeshError, SessionError
from distensor.core.modes import Mode
from distensor.core.session import get_session, is_initialized
from distensor.mesh.cache import TTLCache, get_mesh_cache
from distensor.mesh.types import Availability, AvailabilityWindow, MeshInfo

# Cache key for mesh info
_MESH_CACHE_KEY = "mesh_info"

# Default endpoints by mode
_DEFAULT_SANDBOX_ENDPOINT = "localhost:50051"
_DEFAULT_PRODUCTION_ENDPOINT = "api.distensor.dev:443"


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
    if mode == Mode.PRODUCTION:
        return os.environ.get("DISTENSOR_HUB_ENDPOINT", _DEFAULT_PRODUCTION_ENDPOINT)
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
