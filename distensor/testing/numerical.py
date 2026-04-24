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
            param.data = torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.02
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
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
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
        self.blocks = nn.ModuleList([_TinyTransformerBlock(dim, heads) for _ in range(layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class _BertEncoderBlock(nn.Module):
    """BERT-style post-norm encoder block (LayerNorm *after* residual).

    Uses LayerNorm with learnable affine (gamma, beta) — both are Replicate()
    across the TP group. No causal mask.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.ln1 = nn.LayerNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4, bias=True)
        self.mlp_down = nn.Linear(dim * 4, dim, bias=True)
        self.ln2 = nn.LayerNorm(dim)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        attn = torch.softmax(attn, dim=-1)
        h = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = self.ln1(x + self.o_proj(h))
        x = self.ln2(x + self.mlp_down(F.gelu(self.mlp_up(x))))
        return x


class _BertEncoder(nn.Module):
    """Encoder-only transformer with token embedding, post-norm blocks, and head.

    Named-param layout (relevant for TP):
    - ``embed.weight``              → Replicate()
    - ``blocks.N.{q,k,v,o}_proj.*`` → Shard(dim=0|1) across TP
    - ``blocks.N.ln{1,2}.{weight,bias}`` → Replicate()
    - ``blocks.N.mlp_up.*``         → Shard(dim=0)
    - ``blocks.N.mlp_down.*``       → Shard(dim=1), bias Replicate()
    - ``head.weight``               → Shard(dim=0)
    """

    def __init__(self, vocab: int, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_BertEncoderBlock(dim, heads) for _ in range(layers)])
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


class _GPTDecoderBlock(nn.Module):
    """GPT-style causal decoder block, pre-norm with RMSNorm."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4, bias=False)
        self.mlp_down = nn.Linear(dim * 4, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(b, s, self.heads, self.head_dim).transpose(1, 2)
        mask = torch.triu(
            torch.full((s, s), float("-inf"), dtype=q.dtype, device=q.device),
            diagonal=1,
        )
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5) + mask
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.o_proj(out)
        x = x + self.mlp_down(F.silu(self.mlp_up(self.norm2(x))))
        return x


class _GPTDecoder(nn.Module):
    """Decoder-only transformer with token + positional embedding and causal attention."""

    def __init__(self, vocab: int, max_seq: int, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.pos_embed = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList([_GPTDecoderBlock(dim, heads) for _ in range(layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s = x.shape
        pos = torch.arange(s, device=x.device).unsqueeze(0).expand(b, s)
        h = self.embed(x) + self.pos_embed(pos)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


class _VAE(nn.Module):
    """Tiny Gaussian VAE: MLP encoder → (mu, logvar) → reparam → MLP decoder.

    Reparameterization uses a caller-supplied ``eps`` tensor so the forward
    pass stays deterministic without touching global RNG state. That lets
    parity tests compare gradients bitwise against a reference.

    Named-param layout (relevant for TP):
    - ``enc.*``, ``dec.*``    → Shard(dim=0|1) across TP
    - ``mu_proj.*``, ``logvar_proj.*`` → Replicate() (low-rank outputs)
    """

    def __init__(self, in_dim: int, hidden: int, latent: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, hidden, bias=True),
            nn.GELU(),
        )
        self.mu_proj = nn.Linear(hidden, latent, bias=True)
        self.logvar_proj = nn.Linear(hidden, latent, bias=True)
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, in_dim, bias=True),
        )

    def forward(
        self, x: torch.Tensor, eps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        mu = self.mu_proj(h)
        logvar = self.logvar_proj(h)
        z = mu + torch.exp(0.5 * logvar) * eps
        recon = self.dec(z)
        return recon, mu, logvar


class _VQVAE(nn.Module):
    """Tiny VQ-VAE with a learnable codebook + straight-through estimator.

    The quantization step is nearest-neighbor lookup in the codebook; the
    gradient flows through the encoder via the STE (``z_q = z_e + (z_q -
    z_e).detach()``). The codebook is Replicate() across the TP group —
    its gradient in the commitment/VQ loss is accumulated rank-locally
    from a sharded encoder, which is exactly the partial-grad case the
    TP replicate-grad AllReduce must repair.

    Named-param layout (relevant for TP):
    - ``enc.*``, ``dec.*``  → Shard(dim=0|1)
    - ``codebook.weight``   → Replicate()
    """

    def __init__(self, in_dim: int, hidden: int, embed_dim: int, num_embeddings: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, embed_dim, bias=True),
        )
        self.codebook = nn.Embedding(num_embeddings, embed_dim)
        self.dec = nn.Sequential(
            nn.Linear(embed_dim, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, in_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_e = self.enc(x)
        # Nearest-neighbor lookup: argmin over ||z_e - e_k||^2.
        flat = z_e.reshape(-1, z_e.shape[-1])
        dists = (
            flat.pow(2).sum(-1, keepdim=True)
            - 2 * flat @ self.codebook.weight.T
            + self.codebook.weight.pow(2).sum(-1)
        )
        indices = dists.argmin(-1)
        z_q_flat = self.codebook(indices)
        z_q = z_q_flat.reshape(z_e.shape)
        # Straight-through: backward grad flows into z_e, codebook gets its
        # own loss term.
        z_q_ste = z_e + (z_q - z_e).detach()
        recon = self.dec(z_q_ste)
        return recon, z_e, z_q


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
        return _init_deterministic(_TinyTransformer(dim=dim, layers=layers, heads=heads), seed=seed)

    @staticmethod
    def bert_encoder(
        vocab: int = 32,
        dim: int = 16,
        layers: int = 2,
        heads: int = 2,
        seed: int = 42,
    ) -> _BertEncoder:
        """Post-norm encoder-only transformer with token embedding.

        Exercises Replicate() on the embedding table, LayerNorm affine
        params (gamma, beta), and the mlp_down bias — every gradient
        path that must pass through the TP replicate-grad AllReduce.
        """
        return _init_deterministic(
            _BertEncoder(vocab=vocab, dim=dim, layers=layers, heads=heads), seed=seed
        )

    @staticmethod
    def gpt_decoder(
        vocab: int = 32,
        max_seq: int = 16,
        dim: int = 16,
        layers: int = 2,
        heads: int = 2,
        seed: int = 42,
    ) -> _GPTDecoder:
        """Causal decoder with token + positional embeddings and RMSNorm."""
        return _init_deterministic(
            _GPTDecoder(vocab=vocab, max_seq=max_seq, dim=dim, layers=layers, heads=heads),
            seed=seed,
        )

    @staticmethod
    def vae(in_dim: int = 16, hidden: int = 12, latent: int = 6, seed: int = 42) -> _VAE:
        """Gaussian VAE (MLP encoder/decoder) with deterministic reparam."""
        return _init_deterministic(_VAE(in_dim=in_dim, hidden=hidden, latent=latent), seed=seed)

    @staticmethod
    def vq_vae(
        in_dim: int = 16,
        hidden: int = 12,
        embed_dim: int = 8,
        num_embeddings: int = 16,
        seed: int = 42,
    ) -> _VQVAE:
        """VQ-VAE with learnable Replicate() codebook and STE through quantization."""
        return _init_deterministic(
            _VQVAE(
                in_dim=in_dim,
                hidden=hidden,
                embed_dim=embed_dim,
                num_embeddings=num_embeddings,
            ),
            seed=seed,
        )


GoldenModels = _GoldenModels()


# --------------------------------------------------------------------- #
# Collective simulation helpers — thin wrappers around primitives that
# remove the CollectiveContext boilerplate from test code.
# --------------------------------------------------------------------- #


def _context(world_size: int) -> CollectiveContext:
    return CollectiveContext(
        participants=[Participant(worker_id=f"w{i}", rank=i) for i in range(world_size)],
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
