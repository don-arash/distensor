"""MPS backend for Apple Silicon."""

import logging
import platform
import subprocess

import torch

from distensor.node.compute.base import ComputeBackend
from distensor.node.compute.capabilities import BackendCapabilities

logger = logging.getLogger(__name__)


class MPSBackend(ComputeBackend):
    """Compute backend for Apple Silicon MPS.

    Provides GPU acceleration on Apple Silicon (M1, M2, M3, etc.)
    using the Metal Performance Shaders framework.

    Limitations vs CUDA:
    - No multi-GPU support
    - Limited FP16 support (depends on PyTorch version)
    - No BF16 support
    - Some operations fall back to CPU
    """

    def __init__(self) -> None:
        """Initialize MPS backend.

        Raises:
            RuntimeError: If MPS is not available.
        """
        if not mps_available():
            raise RuntimeError("MPS is not available")

        self._device = torch.device("mps")
        self._chip_name = self._detect_chip_name()
        self._total_memory = self._estimate_memory()

        logger.info(f"Initialized MPS backend: {self._chip_name}")

    def _detect_chip_name(self) -> str:
        """Detect Apple Silicon chip name."""
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass

        return f"Apple Silicon ({platform.processor()})"

    def _estimate_memory(self) -> int:
        """Estimate available GPU memory.

        MPS shares memory with system RAM, so we estimate
        based on total system memory.
        """
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                total_ram = int(result.stdout.strip())
                # Assume ~75% of RAM can be used for GPU
                return int(total_ram * 0.75)
        except Exception:
            pass

        # Fallback: assume 8GB
        return 8 * (1024**3)

    @property
    def device(self) -> torch.device:
        """Get the PyTorch device."""
        return self._device

    @property
    def device_type(self) -> str:
        """Get the device type string."""
        return "mps"

    def is_available(self) -> bool:
        """Check if MPS is available."""
        return mps_available()

    def capabilities(self) -> BackendCapabilities:
        """Get backend capabilities."""
        return BackendCapabilities(
            backend_type="mps",
            device_name=self._chip_name,
            compute_capability="",
            memory_total_bytes=self._total_memory,
            memory_available_bytes=self.memory_available(),
            supports_fp16=True,
            supports_bf16=False,  # Not supported on MPS
            supports_tf32=False,
            supports_fp8=False,
            supports_flash_attention=False,
            tensor_cores=False,  # Different architecture
            extra={
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
        )

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        try:
            return torch.mps.driver_allocated_memory()
        except AttributeError:
            return 0

    def memory_available(self) -> int:
        """Get currently available memory in bytes."""
        # MPS doesn't provide detailed memory tracking
        # Return estimated total minus allocated
        allocated = self.memory_allocated()
        return max(0, self._total_memory - allocated)

    def memory_reserved(self) -> int:
        """Get reserved memory in bytes."""
        return 0  # MPS doesn't have a separate reserved pool

    def synchronize(self) -> None:
        """Synchronize MPS device."""
        torch.mps.synchronize()

    def empty_cache(self) -> None:
        """Release cached MPS memory."""
        torch.mps.empty_cache()


def mps_available() -> bool:
    """Check if MPS is available."""
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
