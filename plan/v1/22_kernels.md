# Plan 22: Platform-Specific Kernels

## Overview

Implement a kernel registry and dispatch mechanism that enables optimized operations across different compute backends. The system selects the best available kernel implementation based on backend capabilities, with fallback to native PyTorch operations.

---

## Objectives

1. Design kernel registry for optimized operations
2. Implement dispatch based on backend capabilities
3. Support community-contributed kernels
4. Provide fallback to native PyTorch ops
5. Enable kernel selection based on tensor properties

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 21: Compute Backends | `ComputeBackend`, `BackendCapabilities` |
| 07: Primitives | AllReduce, AllGather operations to optimize |

---

## Deliverables

### D22.1: Package Structure

```
distensor/
└── node/
    └── kernels/
        ├── __init__.py           # Public API
        ├── registry.py           # KernelRegistry
        ├── dispatch.py           # Kernel dispatch logic
        ├── base.py               # Kernel ABC
        └── ops/                   # Kernel implementations
            ├── __init__.py
            ├── matmul.py         # Matrix multiplication
            ├── attention.py      # Attention mechanisms
            ├── layernorm.py      # Layer normalization
            ├── softmax.py        # Softmax operations
            └── allreduce.py      # AllReduce optimizations
```

### D22.2: Kernel Base Class (`kernels/base.py`)

```python
# distensor/node/kernels/base.py
"""Base class for kernel implementations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from distensor.node.compute.capabilities import BackendCapabilities


@dataclass(frozen=True)
class KernelSpec:
    """Specification for a kernel.
    
    Attributes:
        name: Unique kernel name (e.g., "matmul", "flash_attention").
        version: Kernel version string.
        supported_backends: Set of backend types this kernel supports.
        supported_dtypes: Set of supported dtypes.
        min_compute_capability: Minimum CUDA compute capability (if applicable).
        requires_tensor_cores: Whether tensor cores are required.
        description: Human-readable description.
    """
    
    name: str
    version: str = "1.0.0"
    supported_backends: frozenset[str] = frozenset({"cuda", "mps", "cpu"})
    supported_dtypes: frozenset[str] = frozenset({"float32", "float16", "bfloat16"})
    min_compute_capability: str = ""
    requires_tensor_cores: bool = False
    description: str = ""
    
    def is_compatible(self, capabilities: BackendCapabilities) -> bool:
        """Check if kernel is compatible with backend capabilities.
        
        Args:
            capabilities: Backend capabilities to check.
            
        Returns:
            True if kernel can run on this backend.
        """
        # Check backend type
        if capabilities.backend_type not in self.supported_backends:
            return False
        
        # Check compute capability for CUDA
        if self.min_compute_capability and capabilities.compute_capability:
            if capabilities.compute_capability < self.min_compute_capability:
                return False
        
        # Check tensor cores
        if self.requires_tensor_cores and not capabilities.tensor_cores:
            return False
        
        return True


class Kernel(ABC):
    """Abstract base class for kernel implementations.
    
    A kernel provides an optimized implementation of a specific operation.
    Multiple kernels can exist for the same operation, optimized for
    different backends or tensor properties.
    """
    
    @property
    @abstractmethod
    def spec(self) -> KernelSpec:
        """Get the kernel specification."""
        ...
    
    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, ...]:
        """Execute the kernel.
        
        Args:
            *args: Positional arguments for the operation.
            **kwargs: Keyword arguments for the operation.
            
        Returns:
            Output tensor(s).
        """
        ...
    
    def estimate_flops(self, *args: Any, **kwargs: Any) -> int:
        """Estimate FLOPs for this operation.
        
        Override in subclasses for accurate estimates.
        
        Returns:
            Estimated floating point operations.
        """
        return 0
    
    def estimate_memory(self, *args: Any, **kwargs: Any) -> int:
        """Estimate memory usage in bytes.
        
        Override in subclasses for accurate estimates.
        
        Returns:
            Estimated memory in bytes.
        """
        return 0


class FallbackKernel(Kernel):
    """Fallback kernel that uses native PyTorch operations."""
    
    def __init__(
        self,
        name: str,
        op_fn: callable,
        description: str = "",
    ) -> None:
        """Initialize fallback kernel.
        
        Args:
            name: Kernel name.
            op_fn: PyTorch function to call.
            description: Description of the operation.
        """
        self._name = name
        self._op_fn = op_fn
        self._description = description
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name=self._name,
            version="fallback",
            description=self._description or f"Fallback kernel for {self._name}",
        )
    
    def __call__(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, ...]:
        return self._op_fn(*args, **kwargs)
```

### D22.3: Kernel Registry (`kernels/registry.py`)

```python
# distensor/node/kernels/registry.py
"""Registry for kernel implementations."""

import logging
from typing import Any

from distensor.node.compute.capabilities import BackendCapabilities
from distensor.node.kernels.base import FallbackKernel, Kernel, KernelSpec

logger = logging.getLogger(__name__)


class KernelRegistry:
    """Registry of kernel implementations.
    
    The registry maintains a mapping of operation names to available
    kernel implementations. When dispatching, it selects the best
    kernel based on backend capabilities and input properties.
    
    Example:
        registry = KernelRegistry()
        
        # Register a custom kernel
        registry.register(MyOptimizedMatmul())
        
        # Get kernel for current backend
        kernel = registry.get("matmul", backend.capabilities())
        result = kernel(a, b)
    """
    
    _instance: "KernelRegistry | None" = None
    
    def __init__(self) -> None:
        # Map: op_name -> list of (priority, kernel)
        self._kernels: dict[str, list[tuple[int, Kernel]]] = {}
        self._fallbacks: dict[str, Kernel] = {}
    
    @classmethod
    def global_registry(cls) -> "KernelRegistry":
        """Get the global kernel registry singleton."""
        if cls._instance is None:
            cls._instance = KernelRegistry()
            cls._instance._register_defaults()
        return cls._instance
    
    def register(
        self,
        kernel: Kernel,
        priority: int = 0,
    ) -> None:
        """Register a kernel implementation.
        
        Higher priority kernels are preferred when multiple
        kernels are compatible with a backend.
        
        Args:
            kernel: Kernel to register.
            priority: Priority (higher = more preferred).
        """
        name = kernel.spec.name
        if name not in self._kernels:
            self._kernels[name] = []
        
        self._kernels[name].append((priority, kernel))
        # Sort by priority descending
        self._kernels[name].sort(key=lambda x: -x[0])
        
        logger.debug(
            f"Registered kernel: {name} v{kernel.spec.version} "
            f"(priority={priority})"
        )
    
    def register_fallback(
        self,
        name: str,
        op_fn: callable,
        description: str = "",
    ) -> None:
        """Register a fallback (native PyTorch) kernel.
        
        Args:
            name: Operation name.
            op_fn: PyTorch function to call.
            description: Description of the operation.
        """
        self._fallbacks[name] = FallbackKernel(name, op_fn, description)
        logger.debug(f"Registered fallback kernel: {name}")
    
    def get(
        self,
        name: str,
        capabilities: BackendCapabilities,
        dtype: str | None = None,
    ) -> Kernel | None:
        """Get the best kernel for an operation.
        
        Args:
            name: Operation name.
            capabilities: Backend capabilities.
            dtype: Tensor dtype (e.g., "float32").
            
        Returns:
            Best compatible kernel, or None if not found.
        """
        if name in self._kernels:
            for _, kernel in self._kernels[name]:
                spec = kernel.spec
                
                # Check compatibility
                if not spec.is_compatible(capabilities):
                    continue
                
                # Check dtype if specified
                if dtype and dtype not in spec.supported_dtypes:
                    continue
                
                return kernel
        
        # Fall back to default
        return self._fallbacks.get(name)
    
    def get_or_fallback(
        self,
        name: str,
        capabilities: BackendCapabilities,
        fallback_fn: callable,
        dtype: str | None = None,
    ) -> Kernel:
        """Get kernel or create ad-hoc fallback.
        
        Args:
            name: Operation name.
            capabilities: Backend capabilities.
            fallback_fn: Function to use if no kernel found.
            dtype: Tensor dtype.
            
        Returns:
            Kernel (registered or ad-hoc fallback).
        """
        kernel = self.get(name, capabilities, dtype)
        if kernel is not None:
            return kernel
        
        return FallbackKernel(name, fallback_fn)
    
    def list_kernels(self, name: str | None = None) -> list[KernelSpec]:
        """List registered kernels.
        
        Args:
            name: If specified, only list kernels for this operation.
            
        Returns:
            List of kernel specifications.
        """
        specs = []
        
        if name is not None:
            if name in self._kernels:
                specs.extend(k.spec for _, k in self._kernels[name])
            if name in self._fallbacks:
                specs.append(self._fallbacks[name].spec)
        else:
            for kernels in self._kernels.values():
                specs.extend(k.spec for _, k in kernels)
            specs.extend(k.spec for k in self._fallbacks.values())
        
        return specs
    
    def _register_defaults(self) -> None:
        """Register default fallback kernels."""
        import torch
        import torch.nn.functional as F
        
        # Matrix operations
        self.register_fallback("matmul", torch.matmul, "Matrix multiplication")
        self.register_fallback("bmm", torch.bmm, "Batched matrix multiplication")
        
        # Activation functions
        self.register_fallback("softmax", F.softmax, "Softmax")
        self.register_fallback("gelu", F.gelu, "GELU activation")
        self.register_fallback("relu", F.relu, "ReLU activation")
        self.register_fallback("silu", F.silu, "SiLU/Swish activation")
        
        # Normalization
        self.register_fallback("layer_norm", F.layer_norm, "Layer normalization")
        self.register_fallback("rms_norm", self._rms_norm_fallback, "RMS normalization")
        
        # Attention
        self.register_fallback(
            "scaled_dot_product_attention",
            F.scaled_dot_product_attention,
            "Scaled dot-product attention",
        )
    
    @staticmethod
    def _rms_norm_fallback(
        x: Any,
        weight: Any,
        eps: float = 1e-6,
    ) -> Any:
        """Fallback RMS normalization."""
        import torch
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        return weight * x


# Global registry accessor
def get_registry() -> KernelRegistry:
    """Get the global kernel registry."""
    return KernelRegistry.global_registry()
```

### D22.4: Kernel Dispatch (`kernels/dispatch.py`)

```python
# distensor/node/kernels/dispatch.py
"""Kernel dispatch utilities."""

from typing import Any

from torch import Tensor

from distensor.node.compute.base import ComputeBackend
from distensor.node.kernels.registry import KernelRegistry, get_registry


def dispatch(
    op_name: str,
    backend: ComputeBackend,
    *args: Any,
    registry: KernelRegistry | None = None,
    **kwargs: Any,
) -> Tensor | tuple[Tensor, ...]:
    """Dispatch an operation to the best available kernel.
    
    Args:
        op_name: Operation name (e.g., "matmul", "softmax").
        backend: Compute backend to dispatch on.
        *args: Positional arguments for the operation.
        registry: Kernel registry (uses global if not provided).
        **kwargs: Keyword arguments for the operation.
        
    Returns:
        Operation result.
        
    Raises:
        RuntimeError: If no kernel available for the operation.
    """
    if registry is None:
        registry = get_registry()
    
    capabilities = backend.capabilities()
    
    # Determine dtype from first tensor argument
    dtype = None
    for arg in args:
        if isinstance(arg, Tensor):
            dtype = str(arg.dtype).split(".")[-1]
            break
    
    kernel = registry.get(op_name, capabilities, dtype)
    if kernel is None:
        raise RuntimeError(
            f"No kernel available for '{op_name}' on "
            f"{capabilities.backend_type} with dtype={dtype}"
        )
    
    return kernel(*args, **kwargs)


class KernelDispatcher:
    """Dispatcher bound to a specific backend.
    
    Example:
        dispatcher = KernelDispatcher(backend)
        
        result = dispatcher.matmul(a, b)
        output = dispatcher.softmax(x, dim=-1)
    """
    
    def __init__(
        self,
        backend: ComputeBackend,
        registry: KernelRegistry | None = None,
    ) -> None:
        """Initialize dispatcher.
        
        Args:
            backend: Compute backend.
            registry: Kernel registry.
        """
        self._backend = backend
        self._registry = registry or get_registry()
        self._capabilities = backend.capabilities()
    
    def __getattr__(self, name: str):
        """Dispatch operation by attribute access.
        
        Allows: dispatcher.matmul(a, b) instead of dispatch("matmul", ...).
        """
        def dispatch_fn(*args, **kwargs):
            return self._dispatch(name, *args, **kwargs)
        return dispatch_fn
    
    def _dispatch(
        self,
        op_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, ...]:
        """Internal dispatch method."""
        dtype = None
        for arg in args:
            if isinstance(arg, Tensor):
                dtype = str(arg.dtype).split(".")[-1]
                break
        
        kernel = self._registry.get(op_name, self._capabilities, dtype)
        if kernel is None:
            raise RuntimeError(
                f"No kernel available for '{op_name}' on "
                f"{self._capabilities.backend_type}"
            )
        
        return kernel(*args, **kwargs)
    
    def has_kernel(self, op_name: str, dtype: str | None = None) -> bool:
        """Check if a kernel is available for an operation."""
        return self._registry.get(op_name, self._capabilities, dtype) is not None
```

### D22.5: Example Kernels

#### Flash Attention (`kernels/ops/attention.py`)

```python
# distensor/node/kernels/ops/attention.py
"""Attention kernel implementations."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from distensor.node.kernels.base import Kernel, KernelSpec


class FlashAttentionKernel(Kernel):
    """Flash Attention using PyTorch's scaled_dot_product_attention.
    
    Uses the efficient SDPA implementation which automatically
    selects Flash Attention, Memory-Efficient Attention, or
    naive attention based on inputs.
    """
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name="attention",
            version="2.0.0",
            supported_backends=frozenset({"cuda"}),
            supported_dtypes=frozenset({"float16", "bfloat16", "float32"}),
            min_compute_capability="8.0",  # Ampere+
            description="Flash Attention via PyTorch SDPA",
        )
    
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Compute scaled dot-product attention.
        
        Args:
            query: Query tensor (B, N, H, D) or (B, H, N, D).
            key: Key tensor.
            value: Value tensor.
            attn_mask: Optional attention mask.
            dropout_p: Dropout probability.
            is_causal: Whether to apply causal mask.
            scale: Attention scale factor.
            
        Returns:
            Attention output.
        """
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
    
    def estimate_flops(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **kwargs: Any,
    ) -> int:
        # Approximate FLOPs for attention
        # 2 * batch * heads * seq_len^2 * head_dim
        B, H, N, D = query.shape
        return 2 * B * H * N * N * D


class MemoryEfficientAttentionKernel(Kernel):
    """Memory-efficient attention for longer sequences."""
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name="attention",
            version="1.0.0",
            supported_backends=frozenset({"cuda", "mps"}),
            supported_dtypes=frozenset({"float16", "float32"}),
            description="Memory-efficient attention",
        )
    
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        # Use memory-efficient path
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=False,
            enable_mem_efficient=True,
        ):
            return F.scaled_dot_product_attention(
                query, key, value, **kwargs
            )
```

#### Optimized LayerNorm (`kernels/ops/layernorm.py`)

```python
# distensor/node/kernels/ops/layernorm.py
"""Layer normalization kernel implementations."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from distensor.node.kernels.base import Kernel, KernelSpec


class FusedLayerNormKernel(Kernel):
    """Fused layer normalization for CUDA."""
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name="layer_norm",
            version="1.0.0",
            supported_backends=frozenset({"cuda"}),
            supported_dtypes=frozenset({"float16", "bfloat16", "float32"}),
            description="Fused layer normalization",
        )
    
    def __call__(
        self,
        input: Tensor,
        normalized_shape: list[int],
        weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-5,
        **kwargs: Any,
    ) -> Tensor:
        return F.layer_norm(input, normalized_shape, weight, bias, eps)


class RMSNormKernel(Kernel):
    """RMS normalization (used in LLaMA, etc.)."""
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name="rms_norm",
            version="1.0.0",
            supported_backends=frozenset({"cuda", "mps", "cpu"}),
            supported_dtypes=frozenset({"float16", "bfloat16", "float32"}),
            description="Root mean square layer normalization",
        )
    
    def __call__(
        self,
        input: Tensor,
        weight: Tensor,
        eps: float = 1e-6,
        **kwargs: Any,
    ) -> Tensor:
        variance = input.pow(2).mean(-1, keepdim=True)
        input = input * torch.rsqrt(variance + eps)
        return weight * input
```

### D22.6: Public API (`kernels/__init__.py`)

```python
# distensor/node/kernels/__init__.py
"""Kernel registry and dispatch for optimized operations.

Provides a mechanism for selecting the best kernel implementation
based on backend capabilities.

Example:
    from distensor.node.kernels import get_registry, dispatch
    from distensor.node.compute import detect_backend
    
    backend = detect_backend()
    
    # Option 1: Direct dispatch
    result = dispatch("matmul", backend, a, b)
    
    # Option 2: Dispatcher object
    from distensor.node.kernels import KernelDispatcher
    dispatcher = KernelDispatcher(backend)
    result = dispatcher.matmul(a, b)
    
    # Option 3: Check available kernels
    registry = get_registry()
    kernels = registry.list_kernels("attention")
"""

from distensor.node.kernels.base import FallbackKernel, Kernel, KernelSpec
from distensor.node.kernels.dispatch import KernelDispatcher, dispatch
from distensor.node.kernels.registry import KernelRegistry, get_registry

__all__ = [
    "FallbackKernel",
    "Kernel",
    "KernelDispatcher",
    "KernelRegistry",
    "KernelSpec",
    "dispatch",
    "get_registry",
]


def register_builtin_kernels() -> None:
    """Register built-in optimized kernels.
    
    Called automatically when importing the module.
    """
    registry = get_registry()
    
    # Register attention kernels
    try:
        from distensor.node.kernels.ops.attention import (
            FlashAttentionKernel,
            MemoryEfficientAttentionKernel,
        )
        registry.register(FlashAttentionKernel(), priority=100)
        registry.register(MemoryEfficientAttentionKernel(), priority=50)
    except ImportError:
        pass
    
    # Register normalization kernels
    try:
        from distensor.node.kernels.ops.layernorm import (
            FusedLayerNormKernel,
            RMSNormKernel,
        )
        registry.register(FusedLayerNormKernel(), priority=50)
        registry.register(RMSNormKernel(), priority=50)
    except ImportError:
        pass


# Auto-register on import
register_builtin_kernels()
```

---

## Community Contributions

The kernel system is designed to support community-contributed optimizations:

```python
# Example: Community kernel contribution
from distensor.node.kernels import Kernel, KernelSpec, get_registry

class MyOptimizedGEMM(Kernel):
    """Custom optimized GEMM for specific hardware."""
    
    @property
    def spec(self) -> KernelSpec:
        return KernelSpec(
            name="matmul",
            version="1.0.0",
            supported_backends=frozenset({"cuda"}),
            min_compute_capability="8.0",
            description="Custom GEMM with tiling optimizations",
        )
    
    def __call__(self, a, b, **kwargs):
        # Custom implementation
        ...

# Register with high priority to override default
get_registry().register(MyOptimizedGEMM(), priority=200)
```

---

## Testing Strategy

### Unit Tests

1. **KernelSpec:**
   - Compatibility checking
   - Backend matching

2. **KernelRegistry:**
   - Registration
   - Priority ordering
   - Fallback behavior

3. **Dispatch:**
   - Correct kernel selection
   - Error handling

### Integration Tests

1. **End-to-End:**
   - Dispatch on different backends
   - Verify results match fallback

---

## Success Criteria

- [ ] `KernelRegistry` correctly prioritizes kernels
- [ ] `dispatch()` selects appropriate kernel for backend
- [ ] Fallback to PyTorch ops works correctly
- [ ] Community kernels can be registered
- [ ] Flash Attention dispatches correctly on compatible GPUs
- [ ] CPU fallback works for all operations

