"""CPU backend (fallback)."""

import gc
import logging
import os
import platform
from pathlib import Path

import torch

from distensor.node.compute.base import ComputeBackend
from distensor.node.compute.capabilities import BackendCapabilities

logger = logging.getLogger(__name__)


class CPUBackend(ComputeBackend):
    """Compute backend for CPU execution.

    Fallback backend when no GPU is available. Supports:
    - Multi-threading via PyTorch's thread pool
    - Intel MKL optimizations (when available)
    - AVX/AVX2/AVX-512 SIMD (when available)
    """

    def __init__(self, num_threads: int | None = None) -> None:
        """Initialize CPU backend.

        Args:
            num_threads: Number of threads for computation.
                        If None, uses all available cores.
        """
        self._device = torch.device("cpu")

        # Set thread count
        if num_threads is not None:
            torch.set_num_threads(num_threads)

        self._num_threads = torch.get_num_threads()
        self._total_memory = self._get_system_memory()

        logger.info(
            f"Initialized CPU backend: {platform.processor() or 'CPU'} "
            f"({self._num_threads} threads)"
        )

    def _get_system_memory(self) -> int:
        """Get total system memory."""
        try:
            import psutil

            return psutil.virtual_memory().total
        except ImportError:
            pass

        # Fallback: Linux
        try:
            with Path("/proc/meminfo").open() as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except Exception:
            pass

        # Fallback: macOS
        try:
            import subprocess

            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return int(result.stdout.strip())
        except Exception:
            pass

        # Default: 8GB
        return 8 * (1024**3)

    def _get_available_memory(self) -> int:
        """Get available system memory."""
        try:
            import psutil

            return psutil.virtual_memory().available
        except ImportError:
            # Estimate as 50% of total
            return self._total_memory // 2

    @property
    def device(self) -> torch.device:
        """Get the PyTorch device."""
        return self._device

    @property
    def device_type(self) -> str:
        """Get the device type string."""
        return "cpu"

    def is_available(self) -> bool:
        """CPU is always available."""
        return True

    def capabilities(self) -> BackendCapabilities:
        """Get backend capabilities."""
        extra: dict[str, str] = {
            "processor": platform.processor() or "Unknown",
            "num_threads": str(self._num_threads),
            "python_version": platform.python_version(),
        }

        # Check for MKL
        if hasattr(torch, "backends") and hasattr(torch.backends, "mkl"):
            extra["mkl_available"] = str(torch.backends.mkl.is_available())

        # Check for OpenMP
        if hasattr(torch, "backends") and hasattr(torch.backends, "openmp"):
            extra["openmp_available"] = str(torch.backends.openmp.is_available())

        return BackendCapabilities(
            backend_type="cpu",
            device_name=platform.processor() or "CPU",
            compute_capability="",
            memory_total_bytes=self._total_memory,
            memory_available_bytes=self._get_available_memory(),
            supports_fp16=True,  # Supported but slower
            supports_bf16=True,  # Recent PyTorch supports this
            supports_tf32=False,
            supports_fp8=False,
            supports_flash_attention=False,
            tensor_cores=False,
            extra=extra,
        )

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        try:
            import psutil

            process = psutil.Process(os.getpid())
            return process.memory_info().rss
        except ImportError:
            return 0

    def memory_available(self) -> int:
        """Get currently available memory in bytes."""
        return self._get_available_memory()

    def memory_reserved(self) -> int:
        """Get reserved memory in bytes."""
        return 0  # No reserved memory on CPU

    def peak_memory_allocated(self) -> int | None:
        """Peak RSS via ``resource.getrusage``.

        macOS reports ``ru_maxrss`` in bytes; Linux reports it in kilobytes.
        Returns ``None`` on platforms where the probe is unavailable.
        """
        try:
            import resource
        except ImportError:
            return None
        usage = resource.getrusage(resource.RUSAGE_SELF)
        maxrss = usage.ru_maxrss
        if platform.system() == "Linux":
            return maxrss * 1024
        return maxrss

    def synchronize(self) -> None:
        """No-op for CPU."""
        pass

    def empty_cache(self) -> None:
        """Trigger garbage collection."""
        gc.collect()
