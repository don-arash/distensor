"""Data-parallel training-step parity on a hard-numbered 16→12→6 MLP.

Each DP rank sees a disjoint slice of a global batch, runs local
forward+backward, then averages gradients across replicas via the simulated
ring AllReduce — exactly what ``DPSyncExecutor.sync_gradients`` does in
its simulation path. After a single optimizer step (SGD / Adam / AdamW),
every replica's weights must match what a single-device torch run on the
full global batch produces.

Parameterized across optimizer kind and DP degree. fp32 tolerances are
picked from ``TOLERANCES`` — ring AllReduce reordering plus Adam's
div+sqrt sit comfortably under ``atol=1e-4``.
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


def _make_optimizer(
    kind: str, params: list[torch.nn.Parameter]
) -> torch.optim.Optimizer:
    if kind == "sgd":
        return torch.optim.SGD(params, lr=_LR)
    if kind == "adam":
        return torch.optim.Adam(params, lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS)
    raise ValueError(f"unknown optimizer kind: {kind}")


def _reference_step(
    optimizer_kind: str,
    global_batch: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run one single-device step on the full batch; return post-step params."""
    model = GoldenModels.mlp_16x6()
    opt = _make_optimizer(optimizer_kind, list(model.parameters()))
    opt.zero_grad()
    out = model(global_batch)
    out.pow(2).sum().backward()
    opt.step()
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def _dp_step(
    optimizer_kind: str,
    global_batch: torch.Tensor,
    dp_degree: int,
) -> dict[str, torch.Tensor]:
    """Run one simulated DP step: per-rank backward → AllReduce(avg) → step."""
    # Every replica starts from the same deterministic init, so their
    # optimizer state and params line up 1:1 with the reference.
    replicas = [GoldenModels.mlp_16x6() for _ in range(dp_degree)]
    optimizers = [
        _make_optimizer(optimizer_kind, list(m.parameters())) for m in replicas
    ]

    # Split the global batch across replicas. Global batch size must divide
    # dp_degree; keep the harness in lockstep with the reference path.
    assert global_batch.shape[0] % dp_degree == 0, "batch must divide dp_degree"
    slices = torch.chunk(global_batch, dp_degree, dim=0)

    for m, opt, x in zip(replicas, optimizers, slices, strict=True):
        opt.zero_grad()
        # Match reference's sum-of-squares loss; scale so the sum over the
        # global batch equals the reference's sum (each rank contributes
        # loss_r = sum(y_r**2), AllReduce(SUM)/dp_degree averages them,
        # which reproduces mean-of-per-rank-sums — but the reference uses
        # sum, so we multiply per-rank loss by dp_degree to compensate).
        (m(x).pow(2).sum() * dp_degree).backward()

    # Collect per-parameter grads across all replicas and synchronize.
    param_names = [name for name, _ in replicas[0].named_parameters()]
    synced: dict[str, torch.Tensor] = {}
    for name in param_names:
        grads = [dict(m.named_parameters())[name].grad for m in replicas]
        assert all(g is not None for g in grads)
        summed = simulate_allreduce(grads, reduce_op=ReduceOp.SUM)
        synced[name] = summed / dp_degree

    # Write synced gradients back to every replica and step.
    for m, opt in zip(replicas, optimizers, strict=True):
        for name, p in m.named_parameters():
            p.grad = synced[name].clone()
        opt.step()

    # After step, every replica has identical params; return rank 0.
    return {name: p.detach().clone() for name, p in replicas[0].named_parameters()}


class DPParityTest(parameterized.TestCase):
    @parameterized.named_parameters(
        ("sgd_dp2", "sgd", 2),
        ("sgd_dp4", "sgd", 4),
        ("adam_dp2", "adam", 2),
        ("adam_dp4", "adam", 4),
        ("adamw_dp2", "adamw", 2),
        ("adamw_dp4", "adamw", 4),
    )
    def test_step_matches_reference(self, optimizer_kind: str, dp_degree: int) -> None:
        global_batch = golden_input((8, 16))
        reference = _reference_step(optimizer_kind, global_batch)
        sharded = _dp_step(optimizer_kind, global_batch, dp_degree)

        for name in reference:
            assert_parity(
                sharded[name],
                reference[name],
                name=f"{optimizer_kind}_dp{dp_degree}_{name}",
            )

    def test_replicas_identical_after_step(self) -> None:
        """Every replica must hold byte-identical params after the sync."""
        global_batch = golden_input((8, 16))
        dp_degree = 4
        replicas = [GoldenModels.mlp_16x6() for _ in range(dp_degree)]
        optimizers = [
            torch.optim.SGD(list(m.parameters()), lr=_LR) for m in replicas
        ]
        slices = torch.chunk(global_batch, dp_degree, dim=0)
        for m, opt, x in zip(replicas, optimizers, slices, strict=True):
            opt.zero_grad()
            (m(x).pow(2).sum() * dp_degree).backward()
        param_names = [n for n, _ in replicas[0].named_parameters()]
        for name in param_names:
            grads = [dict(m.named_parameters())[name].grad for m in replicas]
            synced = simulate_allreduce(grads, reduce_op=ReduceOp.SUM) / dp_degree
            for m in replicas:
                dict(m.named_parameters())[name].grad = synced.clone()
        for _m, opt in zip(replicas, optimizers, strict=True):
            opt.step()
        # All replicas' params must be byte-identical.
        rank0 = dict(replicas[0].named_parameters())
        for r in range(1, dp_degree):
            for name, p in replicas[r].named_parameters():
                self.assertTrue(
                    torch.equal(p, rank0[name]),
                    f"rank {r} drifted on {name}",
                )


if __name__ == "__main__":
    absltest.main()
