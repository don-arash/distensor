"""Compute backends for disTensor nodes.

Provides device abstraction for running on different hardware:
- CUDA (NVIDIA GPUs)
- ROCm (AMD GPUs via HIP)
- MPS (Apple Silicon)
- CPU (fallback)

Example:
    from distensor.node.compute import detect_backend, detect_device_info

    backend = detect_backend()
    print(f"Using {backend.device_type}: {backend.capabilities().device_name}")

    # Get GPU info for registration
    info = detect_device_info()
    print(f"GPU: {info['gpu_type']} with {info['gpu_memory_gb']:.1f} GB")
"""

import logging
from dataclasses import dataclass

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities
from distensor.node.compute.capabilities import BackendCapabilities
from distensor.node.compute.cpu import CPUBackend
from distensor.node.compute.cuda import CUDABackend, cuda_available, cuda_device_count
from distensor.node.compute.mlx_backend import MLXBackend, mlx_available
from distensor.node.compute.mps import MPSBackend, mps_available

logger = logging.getLogger(__name__)

__all__ = [
    "BackendCapabilities",
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "DeviceCapabilities",
    "DeviceInfo",
    "MLXBackend",
    "MPSBackend",
    "cuda_available",
    "cuda_device_count",
    "detect_backend",
    "detect_device_info",
    "list_available_backends",
    "mlx_available",
    "mps_available",
    "rocm_available",
]


@dataclass
class DeviceInfo:
    """Auto-detected device information for hub registration.

    Attributes:
        gpu_type: GPU model name (e.g., "A100", "MI300X", "M2 Pro").
        gpu_memory_gb: Total GPU memory in gigabytes.
        compute_backend: Backend type ("cuda", "rocm", "mps", "cpu").
        device_count: Number of available devices.
    """

    gpu_type: str
    gpu_memory_gb: float
    compute_backend: str
    device_count: int = 1


def rocm_available() -> bool:
    """Check if AMD ROCm (HIP) is available.

    ROCm uses the same torch.cuda API but with HIP backend.
    We detect this via torch.version.hip.
    """
    try:
        import torch

        # ROCm exposes torch.version.hip
        if hasattr(torch.version, "hip") and torch.version.hip is not None:
            return torch.cuda.is_available()
    except Exception:
        pass
    return False


def _is_nvidia_cuda() -> bool:
    """Check if CUDA is NVIDIA (not ROCm/HIP)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        # If hip version exists, this is ROCm not NVIDIA
        return not (hasattr(torch.version, "hip") and torch.version.hip is not None)
    except Exception:
        return False


def detect_backend(
    prefer: str | None = None,
    device_index: int = 0,
) -> ComputeBackend:
    """Auto-detect and create the best available compute backend.

    Detection order (unless `prefer` is specified):
    1. NVIDIA CUDA
    2. AMD ROCm (via HIP)
    3. Apple MPS
    4. CPU (fallback)

    Args:
        prefer: Preferred backend ("cuda", "rocm", "mps", "cpu", "auto").
                If specified and available, uses that backend.
                "auto" triggers auto-detection.
        device_index: GPU device index for CUDA/ROCm.

    Returns:
        Initialized compute backend.

    Raises:
        RuntimeError: If preferred backend is not available.
        ValueError: If unknown backend type is specified.
    """
    # If preference specified, try to use it
    if prefer is not None:
        prefer = prefer.lower()

        if prefer == "auto":
            prefer = None  # Fall through to auto-detection
        elif prefer == "cuda":
            if _is_nvidia_cuda():
                return CUDABackend(device_index=device_index)
            raise RuntimeError("NVIDIA CUDA requested but not available")
        elif prefer == "rocm":
            if rocm_available():
                # ROCm uses CUDA backend with HIP
                return CUDABackend(device_index=device_index)
            raise RuntimeError("AMD ROCm requested but not available")
        elif prefer == "mlx":
            if mlx_available():
                return MLXBackend()
            raise RuntimeError("MLX requested but not available")
        elif prefer == "mps":
            if mps_available():
                return MPSBackend()
            raise RuntimeError("MPS requested but not available")
        elif prefer == "cpu":
            return CPUBackend()
        else:
            raise ValueError(f"Unknown backend: {prefer}")

    # Auto-detect: priority NVIDIA > AMD > MPS > CPU
    # MLX is intentionally NOT auto-selected: today MLXBackend.execute()
    # only works for modules that declare ``__mlx_aware__ = True``, and
    # distensor's stock PyTorch modules do not. Auto-picking MLX over MPS
    # would silently break Apple Silicon execution. Opt in explicitly with
    # ``prefer="mlx"`` once MLX-aware modules exist.
    if _is_nvidia_cuda():
        logger.info("Detected NVIDIA CUDA, using CUDABackend")
        return CUDABackend(device_index=device_index)

    if rocm_available():
        logger.info("Detected AMD ROCm, using CUDABackend (HIP)")
        return CUDABackend(device_index=device_index)

    if mps_available():
        logger.info("Detected Apple MPS, using MPSBackend")
        return MPSBackend()

    logger.info("No GPU detected, using CPUBackend")
    return CPUBackend()


def detect_device_info(device_index: int = 0) -> DeviceInfo:
    """Auto-detect GPU type and memory for hub registration.

    Detects the available compute device and returns information
    suitable for registering with the hub.

    Args:
        device_index: GPU device index (for multi-GPU systems).

    Returns:
        DeviceInfo with gpu_type, gpu_memory_gb, compute_backend.

    Examples:
        >>> info = detect_device_info()
        >>> print(f"{info.gpu_type}: {info.gpu_memory_gb:.1f} GB ({info.compute_backend})")
        NVIDIA A100-SXM4-80GB: 80.0 GB (cuda)
    """
    import torch

    # Check NVIDIA CUDA
    if _is_nvidia_cuda():
        props = torch.cuda.get_device_properties(device_index)
        return DeviceInfo(
            gpu_type=props.name,
            gpu_memory_gb=props.total_memory / (1024**3),
            compute_backend="cuda",
            device_count=torch.cuda.device_count(),
        )

    # Check AMD ROCm
    if rocm_available():
        props = torch.cuda.get_device_properties(device_index)
        # AMD GPUs report their name via the same API
        return DeviceInfo(
            gpu_type=props.name,
            gpu_memory_gb=props.total_memory / (1024**3),
            compute_backend="rocm",
            device_count=torch.cuda.device_count(),
        )

    # Check Apple MPS
    # NOTE: MLX is intentionally not advertised here. Worker capability
    # advertising must reflect what the worker can actually execute, and
    # MLXBackend.execute() currently only handles MLX-aware modules. See
    # detect_backend() for the rationale.
    if mps_available():
        backend = MPSBackend()
        caps = backend.capabilities()
        chip_name = _simplify_apple_chip_name(caps.device_name)
        return DeviceInfo(
            gpu_type=chip_name,
            gpu_memory_gb=caps.memory_total_bytes / (1024**3),
            compute_backend="mps",
            device_count=1,
        )

    # CPU fallback
    import os

    cpu_count = os.cpu_count() or 1
    return DeviceInfo(
        gpu_type="CPU",
        gpu_memory_gb=0.0,
        compute_backend="cpu",
        device_count=cpu_count,
    )


def _simplify_apple_chip_name(chip_name: str) -> str:
    """Reduce a long Apple chip string to its short marketing name.

    e.g. "Apple M2 Pro" -> "M2 Pro"
    """
    if "Apple" not in chip_name:
        return chip_name
    for chip in [
        "M4 Ultra",
        "M4 Max",
        "M4 Pro",
        "M4",
        "M3 Ultra",
        "M3 Max",
        "M3 Pro",
        "M3",
        "M2 Ultra",
        "M2 Max",
        "M2 Pro",
        "M2",
        "M1 Ultra",
        "M1 Max",
        "M1 Pro",
        "M1",
    ]:
        if chip in chip_name:
            return chip
    return chip_name


def list_available_backends() -> list[str]:
    """List available compute backends.

    Returns:
        List of available backend names.
    """
    available = ["cpu"]  # Always available

    if _is_nvidia_cuda():
        available.append("cuda")

    if rocm_available():
        available.append("rocm")

    if mlx_available():
        available.append("mlx")

    if mps_available():
        available.append("mps")

    return available
