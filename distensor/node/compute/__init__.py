"""Compute backends for disTensor nodes.

Provides device abstraction for running on different hardware:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon)
- CPU (fallback)

Example:
    from distensor.node.compute import detect_backend

    backend = detect_backend()
    print(f"Using {backend.device_type}: {backend.capabilities().device_name}")
"""

import logging

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities
from distensor.node.compute.capabilities import BackendCapabilities
from distensor.node.compute.cpu import CPUBackend
from distensor.node.compute.cuda import CUDABackend, cuda_available, cuda_device_count
from distensor.node.compute.mps import MPSBackend, mps_available

logger = logging.getLogger(__name__)

__all__ = [
    "BackendCapabilities",
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "DeviceCapabilities",
    "MPSBackend",
    "cuda_available",
    "cuda_device_count",
    "detect_backend",
    "list_available_backends",
    "mps_available",
]


def detect_backend(
    prefer: str | None = None,
    device_index: int = 0,
) -> ComputeBackend:
    """Auto-detect and create the best available compute backend.

    Detection order (unless `prefer` is specified):
    1. CUDA (NVIDIA GPU)
    2. MPS (Apple Silicon)
    3. CPU (fallback)

    Args:
        prefer: Preferred backend ("cuda", "mps", "cpu").
                If specified and available, uses that backend.
        device_index: GPU device index for CUDA.

    Returns:
        Initialized compute backend.

    Raises:
        RuntimeError: If preferred backend is not available.
        ValueError: If unknown backend type is specified.
    """
    # If preference specified, try to use it
    if prefer is not None:
        prefer = prefer.lower()

        if prefer == "cuda":
            if cuda_available():
                return CUDABackend(device_index=device_index)
            raise RuntimeError("CUDA requested but not available")

        if prefer == "mps":
            if mps_available():
                return MPSBackend()
            raise RuntimeError("MPS requested but not available")

        if prefer == "cpu":
            return CPUBackend()

        raise ValueError(f"Unknown backend: {prefer}")

    # Auto-detect
    if cuda_available():
        logger.info("Detected CUDA, using CUDABackend")
        return CUDABackend(device_index=device_index)

    if mps_available():
        logger.info("Detected MPS, using MPSBackend")
        return MPSBackend()

    logger.info("No GPU detected, using CPUBackend")
    return CPUBackend()


def list_available_backends() -> list[str]:
    """List available compute backends.

    Returns:
        List of available backend names.
    """
    available = ["cpu"]  # Always available

    if cuda_available():
        available.append("cuda")

    if mps_available():
        available.append("mps")

    return available
