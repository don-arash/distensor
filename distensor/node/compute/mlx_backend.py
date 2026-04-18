"""Apple MLX backend for Apple Silicon (M-series).

MLX is Apple's array framework optimized for Apple Silicon. It supports
BF16 natively (unlike PyTorch MPS), uses unified memory zero-copy on
M-series, and offers better performance for many operations.

Conversion boundary
-------------------
PyTorch is the orchestration layer (modules, autograd, sharding) for
distensor. This backend bridges PyTorch tensors to MLX arrays only at
``execute()`` boundaries:

    Entry:  torch.Tensor → .detach().cpu().numpy() → mx.array(np_arr)
    Exit:   mx.array → np.array(mlx_arr) → torch.from_numpy(...).clone()

MLX→numpy is zero-copy on Apple Silicon's unified memory.
numpy→torch via ``.clone()`` is one real copy. The clone is REQUIRED:
``torch.from_numpy`` returns a tensor that shares storage with the numpy
array, but that numpy array is itself a view of an MLX array. If MLX
garbage-collects the original, the torch tensor becomes invalid. Cloning
copies the data into torch-owned storage.

Limitations
-----------
- Forward only. Backward passes need ``mlx.core.grad`` (a different API
  from PyTorch autograd) and are not implemented.
- ``execute()`` falls through to PyTorch when the module is not MLX-aware,
  to keep the existing distensor training pipeline functional.
- ``gpu_utilization`` is always reported as 0.0 (MLX has no public API
  for utilization percentage).

The primary value of this backend today is:
1. **Capability advertising** — workers report ``mlx_available=true`` and
   BF16 support so the cloud scheduler can target them appropriately.
2. **Memory tracking** — uses ``mx.metal.get_active_memory()`` which is
   more accurate than ``torch.mps.driver_allocated_memory()``.
3. **Future MLX-native ops** — forward execution path ready for plug-in
   MLX modules.
"""

from __future__ import annotations

import contextlib
import logging
import platform
import subprocess
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from distensor.node.compute.base import ComputeBackend
from distensor.node.compute.capabilities import BackendCapabilities

logger = logging.getLogger(__name__)


def mlx_available() -> bool:
    """Return True iff MLX is installed and we are on Apple Silicon."""
    if platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


class MLXBackend(ComputeBackend):
    """Compute backend backed by Apple MLX.

    See module docstring for the bridge cost model and limitations.
    """

    def __init__(self) -> None:
        if not mlx_available():
            raise RuntimeError("MLX is not available")
        import mlx.core as mx  # local import keeps non-Mac envs clean

        self._mx = mx
        self._device = torch.device("cpu")  # results materialize as cpu tensors
        self._chip_name = self._detect_chip_name()
        self._total_memory = self._estimate_memory()
        self._mlx_version = self._get_mlx_version()
        logger.info(f"Initialized MLX backend: {self._chip_name}, MLX {self._mlx_version}")

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def device_type(self) -> str:
        return "mlx"

    def is_available(self) -> bool:
        return mlx_available()

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_type="mlx",
            device_name=self._chip_name,
            compute_capability="",
            memory_total_bytes=self._total_memory,
            memory_available_bytes=self.memory_available(),
            supports_fp16=True,
            supports_bf16=True,  # MLX supports BF16 on M-series
            supports_tf32=False,
            supports_fp8=False,
            supports_flash_attention=False,
            tensor_cores=False,
            extra={
                "mlx_available": "true",
                "mlx_version": self._mlx_version,
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
        )

    def memory_allocated(self) -> int:
        try:
            return int(self._mx.metal.get_active_memory())
        except (AttributeError, RuntimeError):
            return 0

    def memory_available(self) -> int:
        return max(0, self._total_memory - self.memory_allocated())

    def memory_reserved(self) -> int:
        try:
            return int(self._mx.metal.get_peak_memory())
        except (AttributeError, RuntimeError):
            return 0

    def peak_memory_allocated(self) -> int | None:
        try:
            return int(self._mx.metal.get_peak_memory())
        except (AttributeError, RuntimeError):
            return None

    def synchronize(self) -> None:
        # synchronize() is a correctness primitive: callers rely on it to
        # guarantee that prior MLX work has finished before torch tensors
        # backed by MLX storage are read. Do NOT swallow failures here —
        # surface them so use-after-free-style bugs cannot hide.
        self._mx.eval(self._mx.array([0]))

    def empty_cache(self) -> None:
        with contextlib.suppress(AttributeError, RuntimeError):
            self._mx.metal.clear_cache()

    def to_device(self, tensor: Tensor) -> Tensor:
        # MLX result tensors materialize on CPU; the bridge happens at
        # execute() time, not on every to_device call.
        return tensor.detach().cpu()

    def execute(
        self,
        module: nn.Module,
        inputs: Tensor | tuple[Tensor, ...],
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, ...]:
        """Execute a module.

        Requires the module to declare ``__mlx_aware__ = True``. Silently
        falling back to a PyTorch path would mean the worker advertises
        ``mlx_available=true`` and ``bf16=true`` to the scheduler while
        secretly executing on CPU — a correctness/perf trap. Force the
        caller to either provide an MLX-aware module or pick a different
        backend explicitly via ``prefer=``.
        """
        if not getattr(module, "__mlx_aware__", False):
            raise NotImplementedError(
                f"MLXBackend cannot execute {type(module).__name__}: module is "
                "not MLX-aware (set __mlx_aware__ = True on MLX implementations). "
                "Use prefer='mps' or prefer='cpu' for stock PyTorch modules."
            )

        if isinstance(inputs, tuple):
            mlx_inputs = tuple(self._torch_to_mlx(t) for t in inputs)
            output = module(*mlx_inputs, **kwargs)
        else:
            mlx_input = self._torch_to_mlx(inputs)
            output = module(mlx_input, **kwargs)

        if isinstance(output, tuple):
            return tuple(self._mlx_to_torch(o) for o in output)
        return self._mlx_to_torch(output)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _torch_to_mlx(self, tensor: Tensor):
        np_arr = tensor.detach().cpu().numpy()
        return self._mx.array(np_arr)

    def _mlx_to_torch(self, mlx_arr) -> Tensor:
        import numpy as np

        np_arr = np.array(mlx_arr)
        # .clone() copies into torch-owned storage; safe against MLX GC.
        return torch.from_numpy(np_arr).clone()

    def _detect_chip_name(self) -> str:
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except (OSError, FileNotFoundError, ValueError):
            pass
        return f"Apple Silicon ({platform.processor()})"

    def _estimate_memory(self) -> int:
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                total_ram = int(result.stdout.strip())
                return int(total_ram * 0.75)
        except (OSError, FileNotFoundError, ValueError):
            pass
        return 8 * (1024**3)

    def _get_mlx_version(self) -> str:
        try:
            import mlx

            return getattr(mlx, "__version__", "unknown")
        except ImportError:
            return "unknown"
