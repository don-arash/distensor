"""Numerical parity harness for disTensor.

Shared fixtures, determinism setup, dtype-aware tolerances, and
hard-numbered golden models/inputs used by ``tests/numerical/`` and the
sandbox ``grad_correctness`` scenario. Keep this module zero-dep on the
distributed runtime — the harness is a single-process apples-to-apples
reference for collective and training code paths.

Usage::

    from distensor.testing import set_deterministic, GoldenModels, assert_parity

    set_deterministic()
    model = GoldenModels.mlp_16x6()
    reference = _run_single_device(model, batch)
    sharded = _run_sharded(model, batch)
    assert_parity(sharded, reference, dtype=torch.float32, name="mlp_16x6")
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from distensor.primitives import (
    CollectiveContext,
    Participant,
    ReduceOp,
    create_allgather,
    create_allreduce,
    create_reducescatter,
)

# Dtype-aware (atol, rtol) pairs. Promoted from the sandbox grad_correctness
# scenario so every parity test in the repo speaks the same language. fp32
# tolerances absorb ring-AllReduce reduction-order noise (~1e-9) and Adam's
# div/sqrt rounding (~1e-7) with headroom; bf16's ~3 decimal digits of
# mantissa force a much looser floor.
TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-7, 1e-7),
    torch.float32: (1e-4, 1e-4),
    torch.bfloat16: (5e-2, 5e-2),
    torch.float16: (1e-3, 1e-3),
}


def set_deterministic(seed: int = 42) -> None:
    """Seed every RNG we care about and turn on deterministic kernels.

    Intentionally uses ``warn_only=True`` for ``use_deterministic_algorithms``
    because some CPU paths (e.g. ``nn.functional.interpolate``) still lack
    deterministic implementations — we want reproducibility where possible
    without the harness refusing to run.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # CuBLAS needs this for deterministic matmul under CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _resolve_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    return TOLERANCES.get(dtype, (1e-4, 1e-4))


def assert_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    name: str = "",
    atol: float | None = None,
    rtol: float | None = None,
) -> None:
    """Assert ``actual`` matches ``reference`` within dtype-appropriate tolerances.

    Raises ``AssertionError`` with the max absolute and relative deviation so
    test output points at *which* parity test diverged by how much, not just
    "allclose failed".
    """
    if actual.shape != reference.shape:
        raise AssertionError(
            f"[{name}] shape mismatch: actual={tuple(actual.shape)} "
            f"reference={tuple(reference.shape)}"
        )
    resolved_dtype = dtype if dtype is not None else reference.dtype
    default_atol, default_rtol = _resolve_tolerance(resolved_dtype)
    use_atol = default_atol if atol is None else atol
    use_rtol = default_rtol if rtol is None else rtol

    a = actual.detach().to(torch.float64)
    b = reference.detach().to(torch.float64)
    abs_diff = (a - b).abs()
    max_abs = float(abs_diff.max())
    rel_denom = b.abs().clamp(min=1e-12)
    max_rel = float((abs_diff / rel_denom).max())

    if not torch.allclose(a, b, atol=use_atol, rtol=use_rtol):
        raise AssertionError(
            f"[{name}] parity failed: max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
            f"(atol={use_atol:.1e} rtol={use_rtol:.1e} dtype={resolved_dtype})"
        )


def golden_input(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> torch.Tensor:
    """Deterministic input tensor with fixed stats.

    Built from a dedicated ``torch.Generator`` so callers can request golden
    inputs without perturbing the global RNG state their model init relies
    on. Values are drawn from ``N(0, 1)`` on CPU.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=dtype)


# --------------------------------------------------------------------- #
# Hard-numbered golden models.
# --------------------------------------------------------------------- #


def _init_deterministic(module: nn.Module, seed: int = 42) -> nn.Module:
    """Initialize ``module`` weights from a fixed generator.

    Fills every parameter with ``N(0, 0.02)`` values drawn from a dedicated
    generator so two calls to the same ``GoldenModels.foo()`` produce
    byte-identical weights regardless of the caller's RNG state.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    for _, param in module.named_parameters():
        with torch.no_grad():
            param.data = torch.randn(
                param.shape, generator=gen, dtype=param.dtype
            ) * 0.02
    return module


class _LinearStack(nn.Module):
    """Two-layer MLP (16→12→6) with GELU, for DP/ZeRO parity tests."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 12, bias=True)
        self.fc2 = nn.Linear(12, 6, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _TinyTransformerBlock(nn.Module):
    """Minimal pre-norm attention+MLP block used by ``tiny_transformer``."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 2, bias=False)
        self.mlp_down = nn.Linear(dim * 2, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.o_proj(out)
        x = x + self.mlp_down(F.silu(self.mlp_up(self.norm2(x))))
        return x


class _TinyTransformer(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.blocks = nn.ModuleList(
            [_TinyTransformerBlock(dim, heads) for _ in range(layers)]
        )
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


@dataclass(frozen=True)
class _GoldenModels:
    """Hard-numbered tiny models with deterministic init.

    Every constructor returns a fresh module with weights drawn from a
    dedicated, fixed generator — safe to call multiple times without
    seeding side effects.
    """

    @staticmethod
    def linear_8x8(seed: int = 42) -> nn.Linear:
        """Single 8x8 Linear layer for TP-shard parity tests."""
        return _init_deterministic(nn.Linear(8, 8, bias=True), seed=seed)

    @staticmethod
    def mlp_16x6(seed: int = 42) -> _LinearStack:
        """16→12→6 two-layer MLP with GELU for DP/ZeRO tests."""
        return _init_deterministic(_LinearStack(), seed=seed)

    @staticmethod
    def tiny_transformer(
        dim: int = 16,
        layers: int = 2,
        heads: int = 2,
        seed: int = 42,
    ) -> _TinyTransformer:
        """Pre-norm transformer stack for PP and combined-parallelism tests."""
        return _init_deterministic(
            _TinyTransformer(dim=dim, layers=layers, heads=heads), seed=seed
        )


GoldenModels = _GoldenModels()


# --------------------------------------------------------------------- #
# Collective simulation helpers — thin wrappers around primitives that
# remove the CollectiveContext boilerplate from test code.
# --------------------------------------------------------------------- #


def _context(world_size: int) -> CollectiveContext:
    return CollectiveContext(
        participants=[
            Participant(worker_id=f"w{i}", rank=i) for i in range(world_size)
        ],
    )


def simulate_allreduce(
    tensors: list[torch.Tensor],
    *,
    reduce_op: ReduceOp = ReduceOp.SUM,
    algorithm: str = "ring",
) -> torch.Tensor:
    """Run a single-process AllReduce over ``tensors`` from each rank.

    Returns the reduced tensor (identical on every rank in the real
    distributed case). Uses the ``all_tensors=`` simulation hook in
    ``distensor.primitives`` — same code path ``TPSyncExecutor`` /
    ``DPSyncExecutor`` take when in simulation mode.
    """
    if not tensors:
        raise ValueError("simulate_allreduce requires at least one tensor")
    ctx = _context(len(tensors))
    op = create_allreduce(algorithm, reduce_op)
    return op.execute(tensors[0], ctx, all_tensors=tensors)


def simulate_allgather(
    tensors: list[torch.Tensor],
    *,
    gather_dim: int = 0,
    algorithm: str = "ring",
) -> torch.Tensor:
    """Run a single-process AllGather and return the concatenated result."""
    if not tensors:
        raise ValueError("simulate_allgather requires at least one tensor")
    ctx = _context(len(tensors))
    op = create_allgather(algorithm)
    return op.execute(tensors[0], ctx, all_tensors=tensors, gather_dim=gather_dim)


def simulate_reducescatter(
    tensors: list[torch.Tensor],
    *,
    reduce_op: ReduceOp = ReduceOp.SUM,
    algorithm: str = "ring",
) -> list[torch.Tensor]:
    """Run a single-process ReduceScatter and return per-rank output chunks."""
    if not tensors:
        raise ValueError("simulate_reducescatter requires at least one tensor")
    ctx = _context(len(tensors))
    op = create_reducescatter(algorithm, reduce_op)
    return [
        op.execute(tensors[rank], ctx, all_tensors=tensors, my_rank=rank)
        for rank in range(len(tensors))
    ]
