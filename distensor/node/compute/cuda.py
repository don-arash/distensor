"""CUDA backend for NVIDIA GPUs."""

import logging

import torch

from distensor.node.compute.base import ComputeBackend
from distensor.node.compute.capabilities import BackendCapabilities

logger = logging.getLogger(__name__)


class CUDABackend(ComputeBackend):
    """Compute backend for NVIDIA CUDA GPUs.

    Provides optimized execution on NVIDIA GPUs with support for:
    - Mixed precision (FP16, BF16)
    - Tensor cores
    - Flash Attention (when available)
    - Multi-GPU (via device_index)
    """

    def __init__(
        self,
        device_index: int = 0,
        memory_fraction: float = 0.9,
    ) -> None:
        """Initialize CUDA backend.

        Args:
            device_index: GPU device index.
            memory_fraction: Fraction of GPU memory to use.

        Raises:
            RuntimeError: If CUDA is not available or device index is invalid.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Device index {device_index} out of range (have {torch.cuda.device_count()} GPUs)"
            )

        self._device_index = device_index
        self._device = torch.device(f"cuda:{device_index}")
        self._memory_fraction = memory_fraction

        # Set memory fraction
        if memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(
                memory_fraction,
                device_index,
            )

        # Cache device properties
        self._props = torch.cuda.get_device_properties(device_index)

        logger.info(
            f"Initialized CUDA backend: {self._props.name} "
            f"({self._props.total_memory / 1e9:.1f} GB)"
        )

    @property
    def device(self) -> torch.device:
        """Get the PyTorch device."""
        return self._device

    @property
    def device_type(self) -> str:
        """Get the device type string."""
        return "cuda"

    def is_available(self) -> bool:
        """Check if CUDA is available."""
        return torch.cuda.is_available() and self._device_index < torch.cuda.device_count()

    def capabilities(self) -> BackendCapabilities:
        """Get backend capabilities."""
        props = self._props
        major, minor = props.major, props.minor

        # Check for various capabilities
        supports_bf16 = major >= 8  # Ampere+
        supports_tf32 = major >= 8  # Ampere+
        supports_fp8 = major >= 9  # Hopper+
        tensor_cores = major >= 7  # Volta+

        # Check for Flash Attention
        supports_flash = False
        try:
            from torch.nn.functional import scaled_dot_product_attention  # noqa: F401

            supports_flash = True
        except ImportError:
            pass

        return BackendCapabilities(
            backend_type="cuda",
            device_name=props.name,
            compute_capability=f"{major}.{minor}",
            memory_total_bytes=props.total_memory,
            memory_available_bytes=self.memory_available(),
            supports_fp16=True,
            supports_bf16=supports_bf16,
            supports_tf32=supports_tf32,
            supports_fp8=supports_fp8,
            supports_flash_attention=supports_flash,
            tensor_cores=tensor_cores,
            max_threads_per_block=props.max_threads_per_block,
            multiprocessor_count=props.multi_processor_count,
            extra={
                "driver_version": str(torch.version.cuda),
                "device_index": str(self._device_index),
            },
        )

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        return torch.cuda.memory_allocated(self._device)

    def memory_available(self) -> int:
        """Get currently available memory in bytes."""
        total = self._props.total_memory
        allocated = torch.cuda.memory_allocated(self._device)
        reserved = torch.cuda.memory_reserved(self._device)
        # Available = total * fraction - max(allocated, reserved)
        usable = int(total * self._memory_fraction)
        return max(0, usable - max(allocated, reserved))

    def memory_reserved(self) -> int:
        """Get reserved memory in bytes."""
        return torch.cuda.memory_reserved(self._device)

    def peak_memory_allocated(self) -> int:
        """Peak allocated memory since program start or last reset."""
        return torch.cuda.max_memory_allocated(self._device)

    def synchronize(self) -> None:
        """Synchronize CUDA device."""
        torch.cuda.synchronize(self._device)

    def empty_cache(self) -> None:
        """Release cached CUDA memory."""
        torch.cuda.empty_cache()

    def set_memory_fraction(self, fraction: float) -> None:
        """Set maximum memory fraction to use.

        Args:
            fraction: Fraction of total memory (0.0 to 1.0).
        """
        torch.cuda.set_per_process_memory_fraction(fraction, self._device_index)
        self._memory_fraction = fraction


def cuda_available() -> bool:
    """Check if CUDA is available."""
    return torch.cuda.is_available()


def cuda_device_count() -> int:
    """Get number of CUDA devices."""
    return torch.cuda.device_count() if cuda_available() else 0
