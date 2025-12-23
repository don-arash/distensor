"""MPS (Apple Metal) compute backend."""

import torch

from distensor.node.compute.base import ComputeBackend, DeviceCapabilities


class MPSBackend(ComputeBackend):
    """Apple Metal Performance Shaders compute backend.

    Provides GPU acceleration on Apple Silicon devices.
    """

    def __init__(self) -> None:
        """Initialize MPS backend."""
        self._device = torch.device("mps")
        self._capabilities: DeviceCapabilities | None = None

    def is_available(self) -> bool:
        """Check if MPS is available."""
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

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
        """Detect MPS device capabilities."""
        if not self.is_available():
            return DeviceCapabilities(
                device_type="mps",
                device_name="MPS (unavailable)",
                total_memory_bytes=0,
            )

        # MPS doesn't expose memory info directly, estimate from system
        try:
            import subprocess

            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=True,
            )
            total_memory = int(result.stdout.strip())
            # Estimate GPU-accessible memory as ~75% of system RAM
            gpu_memory = int(total_memory * 0.75)
        except Exception:
            gpu_memory = 8 * 1024**3  # Default 8GB

        return DeviceCapabilities(
            device_type="mps",
            device_name="Apple Metal (MPS)",
            total_memory_bytes=gpu_memory,
            supports_fp16=True,
            supports_bf16=False,  # MPS doesn't support bf16 yet
        )

    def memory_allocated(self) -> int:
        """Get currently allocated memory in bytes."""
        if not self.is_available():
            return 0
        # MPS memory tracking via driver_allocated_memory
        try:
            return torch.mps.driver_allocated_memory()
        except AttributeError:
            return 0

    def synchronize(self) -> None:
        """Synchronize MPS operations."""
        if self.is_available():
            torch.mps.synchronize()

    def empty_cache(self) -> None:
        """Free cached MPS memory."""
        if self.is_available():
            torch.mps.empty_cache()
