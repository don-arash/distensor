"""CUDA compute backend."""

import torch

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities


class CUDABackend(ComputeBackend):
    """NVIDIA CUDA compute backend.

    Provides GPU acceleration using CUDA-capable devices.
    """

    def __init__(self, device_index: int = 0) -> None:
        """Initialize CUDA backend.

        Args:
            device_index: GPU index to use.
        """
        self._device_index = device_index
        self._device = torch.device(f"cuda:{device_index}")
        self._capabilities: DeviceCapabilities | None = None

    def is_available(self) -> bool:
        """Check if CUDA is available."""
        return torch.cuda.is_available() and self._device_index < torch.cuda.device_count()

    @property
    def device(self) -> torch.device:
        """Get the torch device."""
        return self._device

    @property
    def capabilities(self) -> DeviceCapabilities:
        """Get hardware capabilities."""
        if self._capabilities is None:
            self._capabilities = self._detect_capabilities()
        return self._capabilities

    def _detect_capabilities(self) -> DeviceCapabilities:
        """Detect CUDA device capabilities."""
        if not self.is_available():
            return DeviceCapabilities(
                device_type="cuda",
                device_name="CUDA (unavailable)",
                total_memory_bytes=0,
            )

        props = torch.cuda.get_device_properties(self._device_index)
        compute_cap = (props.major, props.minor)

        return DeviceCapabilities(
            device_type="cuda",
            device_name=props.name,
            total_memory_bytes=props.total_memory,
            compute_capability=compute_cap,
            supports_fp16=True,
            supports_bf16=compute_cap >= (8, 0),  # Ampere+
            supports_tf32=compute_cap >= (8, 0),
        )

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        if not self.is_available():
            return 0
        return torch.cuda.memory_allocated(self._device_index)

    def memory_reserved(self) -> int:
        """Get reserved memory in bytes."""
        if not self.is_available():
            return 0
        return torch.cuda.memory_reserved(self._device_index)

    def synchronize(self) -> None:
        """Synchronize CUDA operations."""
        if self.is_available():
            torch.cuda.synchronize(self._device_index)

    def empty_cache(self) -> None:
        """Free cached CUDA memory."""
        if self.is_available():
            torch.cuda.empty_cache()

    def set_memory_fraction(self, fraction: float) -> None:
        """Set maximum memory fraction to use.

        Args:
            fraction: Fraction of total memory (0.0 to 1.0).
        """
        if self.is_available():
            torch.cuda.set_per_process_memory_fraction(fraction, self._device_index)
