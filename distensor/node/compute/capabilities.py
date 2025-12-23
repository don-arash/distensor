"""Backend capability reporting."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BackendCapabilities:
    """Capabilities of a compute backend.

    Used by the hub to understand what a node can do
    and make intelligent placement decisions.

    Attributes:
        backend_type: Type identifier ("cuda", "mps", "cpu").
        device_name: Human-readable device name.
        compute_capability: CUDA compute capability (e.g., "8.0") or equivalent.
        memory_total_bytes: Total device memory in bytes.
        memory_available_bytes: Currently available memory.
        supports_fp16: Whether FP16 (half precision) is supported.
        supports_bf16: Whether BF16 (bfloat16) is supported.
        supports_tf32: Whether TF32 is supported (CUDA Ampere+).
        supports_fp8: Whether FP8 is supported.
        supports_flash_attention: Whether Flash Attention is available.
        tensor_cores: Whether tensor cores are available.
        max_threads_per_block: Maximum threads per block (CUDA).
        multiprocessor_count: Number of SMs/compute units.
        bandwidth_gb_s: Memory bandwidth in GB/s.
        extra: Additional backend-specific metadata.
    """

    backend_type: str
    device_name: str = "Unknown"
    compute_capability: str = ""
    memory_total_bytes: int = 0
    memory_available_bytes: int = 0
    supports_fp16: bool = True
    supports_bf16: bool = False
    supports_tf32: bool = False
    supports_fp8: bool = False
    supports_flash_attention: bool = False
    tensor_cores: bool = False
    max_threads_per_block: int = 0
    multiprocessor_count: int = 0
    bandwidth_gb_s: float = 0.0
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def memory_total_gb(self) -> float:
        """Total memory in gigabytes."""
        return self.memory_total_bytes / (1024**3)

    @property
    def memory_available_gb(self) -> float:
        """Available memory in gigabytes."""
        return self.memory_available_bytes / (1024**3)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization.

        Returns:
            Dictionary representation of capabilities.
        """
        return {
            "backend_type": self.backend_type,
            "device_name": self.device_name,
            "compute_capability": self.compute_capability,
            "memory_total_gb": self.memory_total_gb,
            "memory_available_gb": self.memory_available_gb,
            "supports_fp16": self.supports_fp16,
            "supports_bf16": self.supports_bf16,
            "supports_tf32": self.supports_tf32,
            "supports_fp8": self.supports_fp8,
            "supports_flash_attention": self.supports_flash_attention,
            "tensor_cores": self.tensor_cores,
            "max_threads_per_block": self.max_threads_per_block,
            "multiprocessor_count": self.multiprocessor_count,
            "bandwidth_gb_s": self.bandwidth_gb_s,
            "extra": self.extra,
        }


# Backward compatibility alias
DeviceCapabilities = BackendCapabilities

