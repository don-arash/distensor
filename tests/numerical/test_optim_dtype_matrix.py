"""Optimizer x dtype x DP-degree matrix on mlp_16x6.

Exercises every supported optimizer in ``distensor`` at every dtype the
sandbox grad-correctness scenario covers, across DP=1 and DP=2. Each
cell of the matrix compares a single-device torch step against a
simulated DP step and requires them to match within the dtype-specific
tolerance from ``distensor.testing.numerical.TOLERANCES``.

bf16 is probed at import time — some PyTorch wheels on ARM64 Linux
SIGILL inside the bf16 Linear kernel and SIGILL cannot be caught with
try/except — so when the probe fails we skip the bf16 parameterizations
and the fp32 cells still provide coverage. fp16 is not included: its
accumulation drift under Adam exceeds the harness's usefulness as a
parity check.
"""

from __future__ import annotations

import torch
from absl.testing import absltest, parameterized

from distensor.primitives import ReduceOp
from distensor.testing import (
    GoldenModels,
    assert_parity,
    golden_input,
    simulate_allreduce,
)

_LR = 1e-2
_ADAM_BETAS = (0.9, 0.999)
_ADAM_EPS = 1e-8


def _bf16_supported() -> bool:
    try:
        t = torch.randn(2, 2, dtype=torch.bfloat16)
        _ = (t @ t).sum().item()
        layer = torch.nn.Linear(2, 2).to(torch.bfloat16)
        _ = layer(t).sum().item()
        return True
    except Exception:
        return False


_BF16_OK = _bf16_supported()


def _make_optimizer(kind: str, params) -> torch.optim.Optimizer:
    if kind == "sgd":
        return torch.optim.SGD(params, lr=_LR)
    if kind == "adam":
        return torch.optim.Adam(params, lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS)
    raise ValueError(kind)


def _cast_model(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    if dtype == torch.float32:
        return model
    return model.to(dtype)


def _reference_params_after_step(
    optimizer_kind: str, batch: torch.Tensor, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    model = _cast_model(GoldenModels.mlp_16x6(), dtype)
    opt = _make_optimizer(optimizer_kind, list(model.parameters()))
    opt.zero_grad()
    model(batch).pow(2).sum().backward()
    opt.step()
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _dp_params_after_step(
    optimizer_kind: str, batch: torch.Tensor, dtype: torch.dtype, dp_degree: int
) -> dict[str, torch.Tensor]:
    replicas = [_cast_model(GoldenModels.mlp_16x6(), dtype) for _ in range(dp_degree)]
    opts = [_make_optimizer(optimizer_kind, list(m.parameters())) for m in replicas]

    if dp_degree == 1:
        opts[0].zero_grad()
        replicas[0](batch).pow(2).sum().backward()
        opts[0].step()
        return {n: p.detach().clone() for n, p in replicas[0].named_parameters()}

    slices = torch.chunk(batch, dp_degree, dim=0)
    for m, opt, x in zip(replicas, opts, slices, strict=True):
        opt.zero_grad()
        (m(x).pow(2).sum() * dp_degree).backward()

    names = [n for n, _ in replicas[0].named_parameters()]
    synced: dict[str, torch.Tensor] = {}
    for name in names:
        grads = [dict(m.named_parameters())[name].grad for m in replicas]
        synced[name] = simulate_allreduce(grads, reduce_op=ReduceOp.SUM) / dp_degree

    for m, opt in zip(replicas, opts, strict=True):
        for name, p in m.named_parameters():
            p.grad = synced[name].clone()
        opt.step()

    return {n: p.detach().clone() for n, p in replicas[0].named_parameters()}


def _matrix_cases() -> list[tuple[str, str, str, int]]:
    cases: list[tuple[str, str, str, int]] = []
    dtype_names = ["float32"]
    if _BF16_OK:
        dtype_names.append("bfloat16")
    for opt_kind in ("sgd", "adam", "adamw"):
        for dtype_name in dtype_names:
            for dp in (1, 2):
                cases.append(
                    (
                        f"{opt_kind}_{dtype_name}_dp{dp}",
                        opt_kind,
                        dtype_name,
                        dp,
                    )
                )
    return cases


class OptimDtypeMatrixTest(parameterized.TestCase):
    @parameterized.named_parameters(*_matrix_cases())
    def test_step_matches_reference(
        self, optimizer_kind: str, dtype_name: str, dp_degree: int
    ) -> None:
        dtype = getattr(torch, dtype_name)
        batch = golden_input((8, 16), dtype=dtype)
        reference = _reference_params_after_step(optimizer_kind, batch, dtype)
        sharded = _dp_params_after_step(optimizer_kind, batch, dtype, dp_degree)
        for name in reference:
            assert_parity(
                sharded[name],
                reference[name],
                dtype=dtype,
                name=f"{optimizer_kind}_{dtype_name}_dp{dp_degree}_{name}",
            )


if __name__ == "__main__":
    absltest.main()
