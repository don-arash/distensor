"""Base compute backend interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class DeviceCapabilities:
    """Hardware capabilities of a compute device.

    Attributes:
        device_type: Type of device ("cuda", "mps", "cpu").
        device_name: Human-readable device name.
        total_memory_bytes: Total memory available on device.
        compute_capability: Compute capability (CUDA only).
        supports_fp16: Whether device supports FP16.
        supports_bf16: Whether device supports BF16.
        supports_tf32: Whether device supports TF32.
    """

    device_type: str
    device_name: str
    total_memory_bytes: int
    compute_capability: tuple[int, int] | None = None
    supports_fp16: bool = True
    supports_bf16: bool = False
    supports_tf32: bool = False


class ComputeBackend(ABC):
    """Abstract base class for compute backends.

    Each backend wraps a specific hardware type (CUDA, MPS, CPU)
    and provides a uniform interface for device management.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available on the current system."""

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Get the torch device for this backend."""

    @property
    @abstractmethod
    def capabilities(self) -> DeviceCapabilities:
        """Get hardware capabilities."""

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        return 0

    def memory_reserved(self) -> int:
        """Get reserved memory in bytes."""
        return 0

    def synchronize(self) -> None:  # noqa: B027
        """Synchronize device operations.

        Default implementation is a no-op. Override in subclasses
        that require explicit synchronization.
        """

    def empty_cache(self) -> None:  # noqa: B027
        """Free cached memory.

        Default implementation is a no-op. Override in subclasses
        with cache management.
        """

    def set_memory_fraction(self, fraction: float) -> None:
        """Set maximum memory fraction to use.

        Default implementation is a no-op. Override in subclasses
        that support memory fraction control.

        Args:
            fraction: Fraction of total memory (0.0 to 1.0).
        """
        _ = fraction  # Suppress unused parameter warning
