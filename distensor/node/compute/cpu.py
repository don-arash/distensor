"""CPU compute backend."""

import os

import torch

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities


class CPUBackend(ComputeBackend):
    """CPU compute backend.

    Provides a fallback backend when no GPU is available.
    """

    def __init__(self) -> None:
        """Initialize CPU backend."""
        self._device = torch.device("cpu")
        self._capabilities = self._detect_capabilities()

    def is_available(self) -> bool:
        """CPU is always available."""
        return True

    @property
    def device(self) -> torch.device:
        """Get the torch device."""
        return self._device

    @property
    def capabilities(self) -> DeviceCapabilities:
        """Get hardware capabilities."""
        return self._capabilities

    def _detect_capabilities(self) -> DeviceCapabilities:
        """Detect CPU capabilities."""
        # Try to get system memory
        try:
            import resource

            mem_limit = resource.getrlimit(resource.RLIMIT_AS)[0]
            if mem_limit < 0:
                # Get physical memory as fallback
                mem_limit = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            mem_limit = 8 * 1024**3  # Default to 8GB

        return DeviceCapabilities(
            device_type="cpu",
            device_name="CPU",
            total_memory_bytes=mem_limit,
            supports_fp16=True,
            supports_bf16=hasattr(torch, "bfloat16"),
        )

    def synchronize(self) -> None:
        """No-op for CPU."""
