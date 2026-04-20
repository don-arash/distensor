"""MLX vs MPS forward-pass benchmark for a Llama-style transformer block.

Measures forward latency for:
  1. torch+MPS fp16                (what distensor picks today)
  2. torch+MPS fp32                (MPS baseline, no fp16)
  3. pure MLX fp16                 (upper bound for MLX path)
  4. pure MLX bf16                 (MPS can't do this at all)
  5. MLXBackend.execute() bf16     (includes torch↔MLX bridge cost; what the
                                    real distensor MLXBackend path would do if
                                    the module were __mlx_aware__)

Shape: Llama-7B-ish transformer block.
  hidden=4096, heads=32, head_dim=128, mlp=11008, seq=512, batch=1
"""

from __future__ import annotations

import os
import time

import mlx.core as mx
import mlx.nn as mnn
import numpy as np
import torch
import torch.nn as tnn

HIDDEN = 4096
N_HEADS = 32
HEAD_DIM = 128
MLP = 11008
SEQ = 512
BATCH = int(os.environ.get("BENCH_BATCH", "1"))
WARMUP = 5
ITERS = 20


# ----- torch block -----
class TorchBlock(tnn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.qkv = tnn.Linear(HIDDEN, 3 * HIDDEN, bias=False, dtype=dtype)
        self.o = tnn.Linear(HIDDEN, HIDDEN, bias=False, dtype=dtype)
        self.ln1 = tnn.LayerNorm(HIDDEN, dtype=dtype)
        self.ln2 = tnn.LayerNorm(HIDDEN, dtype=dtype)
        self.gate = tnn.Linear(HIDDEN, MLP, bias=False, dtype=dtype)
        self.up = tnn.Linear(HIDDEN, MLP, bias=False, dtype=dtype)
        self.down = tnn.Linear(MLP, HIDDEN, bias=False, dtype=dtype)

    def forward(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).view(BATCH, SEQ, 3, N_HEADS, HEAD_DIM)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = tnn.functional.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(BATCH, SEQ, HIDDEN)
        x = x + self.o(attn)
        h = self.ln2(x)
        x = x + self.down(tnn.functional.silu(self.gate(h)) * self.up(h))
        return x


# ----- MLX block -----
class MLXBlock(mnn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.qkv = mnn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
        self.o = mnn.Linear(HIDDEN, HIDDEN, bias=False)
        self.ln1 = mnn.LayerNorm(HIDDEN)
        self.ln2 = mnn.LayerNorm(HIDDEN)
        self.gate = mnn.Linear(HIDDEN, MLP, bias=False)
        self.up = mnn.Linear(HIDDEN, MLP, bias=False)
        self.down = mnn.Linear(MLP, HIDDEN, bias=False)
        self._cast(dtype)

    def _cast(self, dtype):
        def cast(m):
            for k, v in m.parameters().items():
                if isinstance(v, mx.array):
                    m.update({k: v.astype(dtype)})
        for layer in [self.qkv, self.o, self.ln1, self.ln2, self.gate, self.up, self.down]:
            cast(layer)

    def __call__(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(BATCH, SEQ, 3, N_HEADS, HEAD_DIM)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        scale = 1.0 / (HEAD_DIM ** 0.5)
        attn = mx.softmax((q @ k.transpose(0, 1, 3, 2)) * scale, axis=-1) @ v
        attn = attn.transpose(0, 2, 1, 3).reshape(BATCH, SEQ, HIDDEN)
        x = x + self.o(attn)
        h = self.ln2(x)
        x = x + self.down(mnn.silu(self.gate(h)) * self.up(h))
        return x


def bench_torch(block, x, sync):
    for _ in range(WARMUP):
        _ = block(x)
    sync()
    t = time.perf_counter()
    for _ in range(ITERS):
        _ = block(x)
    sync()
    return (time.perf_counter() - t) / ITERS * 1000


def bench_mlx(block, x):
    for _ in range(WARMUP):
        y = block(x)
        mx.eval(y)
    t = time.perf_counter()
    for _ in range(ITERS):
        y = block(x)
        mx.eval(y)
    return (time.perf_counter() - t) / ITERS * 1000


def bench_mlx_with_bridge(mlx_block, torch_input):
    def one():
        np_in = torch_input.detach().cpu().numpy()
        mx_in = mx.array(np_in)
        mx_out = mlx_block(mx_in)
        mx.eval(mx_out)
        np_out = np.array(mx_out)
        return torch.from_numpy(np_out).clone()
    for _ in range(WARMUP):
        _ = one()
    t = time.perf_counter()
    for _ in range(ITERS):
        _ = one()
    return (time.perf_counter() - t) / ITERS * 1000


print(f"Shape: batch={BATCH} seq={SEQ} hidden={HIDDEN} heads={N_HEADS} mlp={MLP}")
print(f"Iters: {ITERS} (after {WARMUP} warmup)\n")

results = {}

# torch mps fp16
block_mps_fp16 = TorchBlock(torch.float16).to("mps")
x_mps_fp16 = torch.randn(BATCH, SEQ, HIDDEN, device="mps", dtype=torch.float16)
results["torch MPS fp16"] = bench_torch(block_mps_fp16, x_mps_fp16, torch.mps.synchronize)

# torch mps fp32
block_mps_fp32 = TorchBlock(torch.float32).to("mps")
x_mps_fp32 = torch.randn(BATCH, SEQ, HIDDEN, device="mps", dtype=torch.float32)
results["torch MPS fp32"] = bench_torch(block_mps_fp32, x_mps_fp32, torch.mps.synchronize)

# pure mlx fp16
block_mlx_fp16 = MLXBlock(mx.float16)
x_mlx_fp16 = mx.random.normal((BATCH, SEQ, HIDDEN)).astype(mx.float16)
mx.eval(x_mlx_fp16)
results["pure MLX fp16"] = bench_mlx(block_mlx_fp16, x_mlx_fp16)

# pure mlx bf16
block_mlx_bf16 = MLXBlock(mx.bfloat16)
x_mlx_bf16 = mx.random.normal((BATCH, SEQ, HIDDEN)).astype(mx.bfloat16)
mx.eval(x_mlx_bf16)
results["pure MLX bf16"] = bench_mlx(block_mlx_bf16, x_mlx_bf16)

# pure mlx fp32
block_mlx_fp32 = MLXBlock(mx.float32)
x_mlx_fp32 = mx.random.normal((BATCH, SEQ, HIDDEN)).astype(mx.float32)
mx.eval(x_mlx_fp32)
results["pure MLX fp32"] = bench_mlx(block_mlx_fp32, x_mlx_fp32)

# bridge cost: torch tensor in fp32 → mlx bf16 forward → torch tensor out
x_torch_fp32 = torch.randn(BATCH, SEQ, HIDDEN, dtype=torch.float32)
results["MLX bf16 + torch bridge"] = bench_mlx_with_bridge(block_mlx_bf16, x_torch_fp32)

print(f"{'config':<30} {'ms/step':>10}  {'vs MPS fp16':>12}")
print("-" * 60)
base = results["torch MPS fp16"]
for k, v in results.items():
    ratio = base / v
    mark = ""
    if k == "pure MLX bf16":
        mark = "  ← BF16 unavailable on MPS"
    print(f"{k:<30} {v:>9.2f}   {ratio:>10.2f}x{mark}")
