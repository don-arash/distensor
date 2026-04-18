"""Abstract base class for compute backends."""

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from distensor.node.compute.capabilities import BackendCapabilities

DeviceCapabilities = BackendCapabilities


class ComputeBackend(ABC):
    """Abstract base class for compute backends.

    A compute backend manages execution on a specific device type.
    Implementations handle device-specific initialization, memory
    management, and optimizations.
    """

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Get the PyTorch device for this backend."""
        ...

    @property
    @abstractmethod
    def device_type(self) -> str:
        """Get the device type string ("cuda", "mps", "cpu")."""
        ...

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Get backend capabilities for mesh queries.

        Returns:
            BackendCapabilities describing this backend.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available on the current system."""
        ...

    @abstractmethod
    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        ...

    @abstractmethod
    def memory_available(self) -> int:
        """Get currently available memory in bytes."""
        ...

    @abstractmethod
    def memory_reserved(self) -> int:
        """Get reserved memory (cached) in bytes."""
        ...

    def peak_memory_allocated(self) -> int | None:
        """Get peak memory allocated since process / backend start.

        Default is ``None`` meaning the backend cannot report a peak. CUDA
        and CPU backends override this. The hub distinguishes "0 peak"
        from "unsupported" via this ``None`` signal in diagnostics.
        """
        return None

    def memory_stats(self) -> dict[str, int]:
        """Get memory statistics.

        Returns:
            Dict with 'allocated', 'available', 'reserved' keys. The
            'peak_allocated' key is included only when the backend
            supports it (``peak_memory_allocated() is not None``).
        """
        stats = {
            "allocated": self.memory_allocated(),
            "available": self.memory_available(),
            "reserved": self.memory_reserved(),
        }
        peak = self.peak_memory_allocated()
        if peak is not None:
            stats["peak_allocated"] = peak
        return stats

    @abstractmethod
    def synchronize(self) -> None:
        """Synchronize the device (wait for all operations to complete)."""
        ...

    @abstractmethod
    def empty_cache(self) -> None:
        """Release cached memory back to the system."""
        ...

    def set_memory_fraction(self, fraction: float) -> None:
        """Set maximum memory fraction to use.

        Default implementation is a no-op. Override in subclasses
        that support memory fraction control.

        Args:
            fraction: Fraction of total memory (0.0 to 1.0).
        """
        _ = fraction  # Suppress unused parameter warning

    def to_device(self, tensor: Tensor) -> Tensor:
        """Move tensor to this backend's device.

        Args:
            tensor: Input tensor.

        Returns:
            Tensor on this device.
        """
        return tensor.to(self.device)

    def module_to_device(self, module: nn.Module) -> nn.Module:
        """Move module to this backend's device.

        Args:
            module: PyTorch module.

        Returns:
            Module on this device.
        """
        return module.to(self.device)

    def execute(
        self,
        module: nn.Module,
        inputs: Tensor | tuple[Tensor, ...],
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, ...]:
        """Execute a module on this backend.

        Default implementation just calls the module. Subclasses
        can override for backend-specific optimizations.

        Args:
            module: PyTorch module to execute.
            inputs: Input tensor(s).
            **kwargs: Additional arguments for the module.

        Returns:
            Output tensor(s).
        """
        if isinstance(inputs, tuple):
            inputs = tuple(self.to_device(t) for t in inputs)
        else:
            inputs = self.to_device(inputs)

        return module(inputs, **kwargs)

    def __repr__(self) -> str:
        """String representation of the backend."""
        caps = self.capabilities()
        return (
            f"{self.__class__.__name__}(device={self.device}, memory={caps.memory_total_gb:.1f}GB)"
        )
