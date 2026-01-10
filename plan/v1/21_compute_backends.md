# Plan 21: Compute Backends

## Overview

Implement the compute backend abstraction layer that enables nodes to execute on different hardware platforms (NVIDIA CUDA, Apple Silicon MPS, CPU). The backends provide a unified interface for device management, memory tracking, and tensor execution.

---

## Objectives

1. Define `ComputeBackend` abstract base class
2. Implement `CUDABackend` for NVIDIA GPUs
3. Implement `MPSBackend` for Apple Silicon
4. Implement `CPUBackend` as fallback
5. Create auto-detection logic (CUDA > MPS > CPU)
6. Implement memory management per backend
7. Report capabilities for mesh queries

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 20: Node | Node server that uses backends |

---

## Deliverables

### D21.1: Package Structure

```
distensor/
└── node/
    └── compute/
        ├── __init__.py       # Exports, detect_backend()
        ├── base.py           # ComputeBackend ABC
        ├── capabilities.py   # BackendCapabilities dataclass
        ├── cuda.py           # CUDABackend
        ├── mps.py            # MPSBackend
        └── cpu.py            # CPUBackend
```

### D21.2: Backend Capabilities (`compute/capabilities.py`)

```python
# distensor/node/compute/capabilities.py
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
        supports_fp8: Whether FP8 is supported.
        supports_flash_attention: Whether Flash Attention is available.
        tensor_cores: Whether tensor cores are available.
        max_threads_per_block: Maximum threads per block (CUDA).
        multiprocessor_count: Number of SMs/compute units.
        bandwidth_gb_s: Memory bandwidth in GB/s.
    """
    
    backend_type: str
    device_name: str = "Unknown"
    compute_capability: str = ""
    memory_total_bytes: int = 0
    memory_available_bytes: int = 0
    supports_fp16: bool = True
    supports_bf16: bool = False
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
        """Convert to dictionary for serialization."""
        return {
            "backend_type": self.backend_type,
            "device_name": self.device_name,
            "compute_capability": self.compute_capability,
            "memory_total_gb": self.memory_total_gb,
            "memory_available_gb": self.memory_available_gb,
            "supports_fp16": self.supports_fp16,
            "supports_bf16": self.supports_bf16,
            "supports_fp8": self.supports_fp8,
            "supports_flash_attention": self.supports_flash_attention,
            "tensor_cores": self.tensor_cores,
        }
```

### D21.3: Abstract Base Class (`compute/base.py`)

```python
# distensor/node/compute/base.py
"""Abstract base class for compute backends."""

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from distensor.node.compute.capabilities import BackendCapabilities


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
    
    def memory_stats(self) -> dict[str, int]:
        """Get memory statistics.
        
        Returns:
            Dict with 'allocated', 'available', 'reserved' keys.
        """
        return {
            "allocated": self.memory_allocated(),
            "available": self.memory_available(),
            "reserved": self.memory_reserved(),
        }
    
    @abstractmethod
    def synchronize(self) -> None:
        """Synchronize the device (wait for all operations to complete)."""
        ...
    
    @abstractmethod
    def empty_cache(self) -> None:
        """Release cached memory back to the system."""
        ...
    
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
    
    def is_available(self) -> bool:
        """Check if this backend is available on the system."""
        return True
    
    def __repr__(self) -> str:
        caps = self.capabilities()
        return (
            f"{self.__class__.__name__}("
            f"device={self.device}, "
            f"memory={caps.memory_total_gb:.1f}GB)"
        )
```

### D21.4: CUDA Backend (`compute/cuda.py`)

```python
# distensor/node/compute/cuda.py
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
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Device index {device_index} out of range "
                f"(have {torch.cuda.device_count()} GPUs)"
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
        return self._device
    
    @property
    def device_type(self) -> str:
        return "cuda"
    
    def capabilities(self) -> BackendCapabilities:
        props = self._props
        major, minor = props.major, props.minor
        
        # Check for various capabilities
        supports_bf16 = major >= 8  # Ampere+
        supports_fp8 = major >= 9  # Hopper+
        tensor_cores = major >= 7  # Volta+
        
        # Check for Flash Attention
        supports_flash = False
        try:
            from torch.nn.functional import scaled_dot_product_attention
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
        return torch.cuda.memory_allocated(self._device)
    
    def memory_available(self) -> int:
        total = self._props.total_memory
        allocated = torch.cuda.memory_allocated(self._device)
        reserved = torch.cuda.memory_reserved(self._device)
        # Available = total * fraction - max(allocated, reserved)
        usable = int(total * self._memory_fraction)
        return max(0, usable - max(allocated, reserved))
    
    def memory_reserved(self) -> int:
        return torch.cuda.memory_reserved(self._device)
    
    def synchronize(self) -> None:
        torch.cuda.synchronize(self._device)
    
    def empty_cache(self) -> None:
        torch.cuda.empty_cache()
    
    def is_available(self) -> bool:
        return torch.cuda.is_available()


def cuda_available() -> bool:
    """Check if CUDA is available."""
    return torch.cuda.is_available()


def cuda_device_count() -> int:
    """Get number of CUDA devices."""
    return torch.cuda.device_count() if cuda_available() else 0
```

### D21.5: MPS Backend (`compute/mps.py`)

```python
# distensor/node/compute/mps.py
"""MPS backend for Apple Silicon."""

import logging
import platform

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
        """Initialize MPS backend."""
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")
        
        self._device = torch.device("mps")
        
        # Get chip info
        self._chip_name = self._detect_chip_name()
        
        logger.info(f"Initialized MPS backend: {self._chip_name}")
    
    def _detect_chip_name(self) -> str:
        """Detect Apple Silicon chip name."""
        try:
            # Try to get chip info from system
            import subprocess
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        
        # Fallback
        return f"Apple Silicon ({platform.processor()})"
    
    def _estimate_memory(self) -> int:
        """Estimate available GPU memory.
        
        MPS shares memory with system RAM, so we estimate
        based on total system memory.
        """
        try:
            import subprocess
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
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
        return self._device
    
    @property
    def device_type(self) -> str:
        return "mps"
    
    def capabilities(self) -> BackendCapabilities:
        total_memory = self._estimate_memory()
        
        return BackendCapabilities(
            backend_type="mps",
            device_name=self._chip_name,
            compute_capability="",
            memory_total_bytes=total_memory,
            memory_available_bytes=total_memory,  # MPS doesn't report this well
            supports_fp16=True,  # Supported but may have issues
            supports_bf16=False,  # Not supported on MPS
            supports_fp8=False,
            supports_flash_attention=False,  # Not yet on MPS
            tensor_cores=False,  # Different architecture
            extra={
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
        )
    
    def memory_allocated(self) -> int:
        # MPS doesn't provide detailed memory tracking
        # Return 0 as we can't accurately measure
        return 0
    
    def memory_available(self) -> int:
        return self._estimate_memory()
    
    def memory_reserved(self) -> int:
        return 0
    
    def synchronize(self) -> None:
        # MPS synchronization
        torch.mps.synchronize()
    
    def empty_cache(self) -> None:
        # MPS cache clearing
        torch.mps.empty_cache()
    
    def is_available(self) -> bool:
        return torch.backends.mps.is_available()


def mps_available() -> bool:
    """Check if MPS is available."""
    return (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
```

### D21.6: CPU Backend (`compute/cpu.py`)

```python
# distensor/node/compute/cpu.py
"""CPU backend (fallback)."""

import logging
import os
import platform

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
    
    def __init__(
        self,
        num_threads: int | None = None,
    ) -> None:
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
        
        logger.info(
            f"Initialized CPU backend: {platform.processor()} "
            f"({self._num_threads} threads)"
        )
    
    def _get_system_memory(self) -> int:
        """Get total system memory."""
        try:
            import psutil
            return psutil.virtual_memory().total
        except ImportError:
            pass
        
        # Fallback methods
        try:
            # Linux
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except Exception:
            pass
        
        try:
            # macOS
            import subprocess
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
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
            return self._get_system_memory() // 2
    
    @property
    def device(self) -> torch.device:
        return self._device
    
    @property
    def device_type(self) -> str:
        return "cpu"
    
    def capabilities(self) -> BackendCapabilities:
        total_memory = self._get_system_memory()
        available_memory = self._get_available_memory()
        
        # Check for CPU features
        extra = {
            "processor": platform.processor(),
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
            memory_total_bytes=total_memory,
            memory_available_bytes=available_memory,
            supports_fp16=True,  # Supported but slower
            supports_bf16=True,  # Recent PyTorch supports this
            supports_fp8=False,
            supports_flash_attention=False,
            tensor_cores=False,
            extra=extra,
        )
    
    def memory_allocated(self) -> int:
        # CPU memory is managed by Python/OS
        # Return approximate process memory usage
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss
        except ImportError:
            return 0
    
    def memory_available(self) -> int:
        return self._get_available_memory()
    
    def memory_reserved(self) -> int:
        return 0  # No reserved memory on CPU
    
    def synchronize(self) -> None:
        # No-op for CPU
        pass
    
    def empty_cache(self) -> None:
        # Trigger garbage collection
        import gc
        gc.collect()
    
    def is_available(self) -> bool:
        return True  # CPU is always available
```

### D21.7: Auto-Detection (`compute/__init__.py`)

```python
# distensor/node/compute/__init__.py
"""Compute backends for disTensor nodes.

Provides device abstraction for running on different hardware:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon)
- CPU (fallback)

Example:
    from distensor.node.compute import detect_backend
    
    backend = detect_backend()
    print(f"Using {backend.device_type}: {backend.capabilities().device_name}")
"""

import logging

from distensor.node.compute.base import ComputeBackend
from distensor.node.compute.capabilities import BackendCapabilities
from distensor.node.compute.cpu import CPUBackend
from distensor.node.compute.cuda import CUDABackend, cuda_available, cuda_device_count
from distensor.node.compute.mps import MPSBackend, mps_available

logger = logging.getLogger(__name__)

__all__ = [
    "BackendCapabilities",
    "CPUBackend",
    "CUDABackend",
    "ComputeBackend",
    "MPSBackend",
    "cuda_available",
    "cuda_device_count",
    "detect_backend",
    "mps_available",
]


def detect_backend(
    prefer: str | None = None,
    device_index: int = 0,
) -> ComputeBackend:
    """Auto-detect and create the best available compute backend.
    
    Detection order (unless `prefer` is specified):
    1. CUDA (NVIDIA GPU)
    2. MPS (Apple Silicon)
    3. CPU (fallback)
    
    Args:
        prefer: Preferred backend ("cuda", "mps", "cpu").
                If specified and available, uses that backend.
        device_index: GPU device index for CUDA.
        
    Returns:
        Initialized compute backend.
        
    Raises:
        RuntimeError: If preferred backend is not available.
    """
    # If preference specified, try to use it
    if prefer is not None:
        prefer = prefer.lower()
        
        if prefer == "cuda":
            if cuda_available():
                return CUDABackend(device_index=device_index)
            raise RuntimeError("CUDA requested but not available")
        
        elif prefer == "mps":
            if mps_available():
                return MPSBackend()
            raise RuntimeError("MPS requested but not available")
        
        elif prefer == "cpu":
            return CPUBackend()
        
        else:
            raise ValueError(f"Unknown backend: {prefer}")
    
    # Auto-detect
    if cuda_available():
        logger.info("Detected CUDA, using CUDABackend")
        return CUDABackend(device_index=device_index)
    
    if mps_available():
        logger.info("Detected MPS, using MPSBackend")
        return MPSBackend()
    
    logger.info("No GPU detected, using CPUBackend")
    return CPUBackend()


def list_available_backends() -> list[str]:
    """List available compute backends.
    
    Returns:
        List of available backend names.
    """
    available = ["cpu"]  # Always available
    
    if cuda_available():
        available.append("cuda")
    
    if mps_available():
        available.append("mps")
    
    return available
```

---

## Testing Strategy

### Unit Tests

1. **BackendCapabilities:**
   - Serialization to dict
   - Memory conversions

2. **CUDABackend (if CUDA available):**
   - Initialization
   - Memory tracking
   - Device properties

3. **MPSBackend (if MPS available):**
   - Initialization
   - Chip detection

4. **CPUBackend:**
   - Always available
   - Thread configuration

5. **Auto-detection:**
   - Correct priority order
   - Preference handling

### Integration Tests

1. **Tensor Movement:**
   - Move tensors to device
   - Execute modules

2. **Memory Management:**
   - Track allocations
   - Clear cache

---

## Success Criteria

- [ ] `detect_backend()` returns appropriate backend
- [ ] `CUDABackend` initializes correctly on NVIDIA systems
- [ ] `MPSBackend` initializes correctly on Apple Silicon
- [ ] `CPUBackend` works as fallback everywhere
- [ ] `capabilities()` returns accurate information
- [ ] Memory tracking works for each backend
- [ ] Preference override works correctly

