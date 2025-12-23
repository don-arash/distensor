"""Compute backends for disTensor nodes.

Provides abstraction over different compute devices (CUDA, MPS, CPU).
"""

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities
from distensor.node.compute.cpu import CPUBackend
from distensor.node.compute.cuda import CUDABackend
from distensor.node.compute.mps import MPSBackend


def detect_backend() -> ComputeBackend:
    """Auto-detect the best available compute backend.

    Priority: CUDA > MPS > CPU

    Returns:
        The best available compute backend instance.
    """
    # Try CUDA first
    try:
        backend = CUDABackend()
        if backend.is_available():
            return backend
    except Exception:
        pass

    # Try MPS (Apple Silicon)
    try:
        backend = MPSBackend()
        if backend.is_available():
            return backend
    except Exception:
        pass

    # Fall back to CPU
    return CPUBackend()


__all__ = [
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "DeviceCapabilities",
    "MPSBackend",
    "detect_backend",
]
