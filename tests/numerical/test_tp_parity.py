"""Tensor-parallel forward + backward parity on a hard-numbered 8x8 Linear.

Two sharding patterns are validated end-to-end against a single-device
``nn.Linear(8, 8)`` reference:

* **Column-parallel** — ``Shard(dim=0)`` on both weight and bias. Each rank
  computes its own slice of the output; concat along the feature dim
  reconstructs the full output.
* **Row-parallel** — ``Shard(dim=1)`` on weight, bias replicated. Each rank
  computes a partial product over its input slice; ``AllReduce(SUM)`` sums
  the partials, then the replicated bias is added once.

``simulate_allreduce`` / ``simulate_allgather`` are differentiable (they go
through ``torch.stack().sum()`` / ``torch.cat``), so backward flows through
the sharded graph naturally and the per-parameter grads fall out of a
single ``loss.backward()`` on each path — we then reassemble the sharded
grads and compare them to the reference's full grads.
"""

from __future__ import annotations

import torch
from absl.testing import absltest

from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.primitives import ReduceOp
from distensor.testing import (
    GoldenModels,
    assert_parity,
    golden_input,
    simulate_allgather,
    simulate_allreduce,
)


def _reference_linear_8x8() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run single-device forward+backward; return W, b and their grads."""
    layer = GoldenModels.linear_8x8()
    W = layer.weight.detach().clone().requires_grad_(True)
    b = layer.bias.detach().clone().requires_grad_(True)
    x = golden_input((4, 8))
    y = x @ W.T + b
    y.pow(2).sum().backward()
    assert W.grad is not None and b.grad is not None
    return W.detach().clone(), b.detach().clone(), W.grad.clone(), b.grad.clone()


class TPColumnParallelTest(absltest.TestCase):
    """Column-parallel (Shard(dim=0)): concat outputs across ranks."""

    def test_forward_and_backward(self) -> None:
        ref_W, ref_b, ref_dW, ref_db = _reference_linear_8x8()

        tp_degree = 2
        # Each rank holds a (4, 8) slice of W and a (4,) slice of b.
        W_shards = [
            shard_tensor_for_tp_rank(ref_W, shard_dim=0, tp_rank=r, tp_degree=tp_degree)
            .detach()
            .clone()
            .requires_grad_(True)
            for r in range(tp_degree)
        ]
        b_shards = [
            shard_tensor_for_tp_rank(ref_b, shard_dim=0, tp_rank=r, tp_degree=tp_degree)
            .detach()
            .clone()
            .requires_grad_(True)
            for r in range(tp_degree)
        ]

        x = golden_input((4, 8))
        # Per-rank forward: y_r = x @ W_r^T + b_r, each (batch, 4).
        y_shards = [x @ W_shards[r].T + b_shards[r] for r in range(tp_degree)]
        # AllGather along the feature dim reconstructs the full (batch, 8).
        y_full = simulate_allgather(y_shards, gather_dim=-1)
        self.assertEqual(tuple(y_full.shape), (4, 8))

        y_full.pow(2).sum().backward()

        # Reassemble sharded grads and compare to the reference.
        dW_full = torch.cat([s.grad for s in W_shards], dim=0)
        db_full = torch.cat([s.grad for s in b_shards], dim=0)
        assert_parity(dW_full, ref_dW, name="tp_col_dW")
        assert_parity(db_full, ref_db, name="tp_col_db")


class TPRowParallelTest(absltest.TestCase):
    """Row-parallel (Shard(dim=1) on W, Replicate on b): AllReduce partials."""

    def test_forward_and_backward(self) -> None:
        ref_W, ref_b, ref_dW, ref_db = _reference_linear_8x8()

        tp_degree = 2
        # Each rank holds a (8, 4) slice of W; bias is replicated.
        W_shards = [
            shard_tensor_for_tp_rank(ref_W, shard_dim=1, tp_rank=r, tp_degree=tp_degree)
            .detach()
            .clone()
            .requires_grad_(True)
            for r in range(tp_degree)
        ]
        b = ref_b.detach().clone().requires_grad_(True)

        x = golden_input((4, 8))
        in_shard = x.shape[-1] // tp_degree
        # Per-rank partial product over its input slice: (batch, 8).
        partials = [
            x[..., r * in_shard : (r + 1) * in_shard] @ W_shards[r].T
            for r in range(tp_degree)
        ]
        # AllReduce(SUM) over partials recovers the full pre-bias activation.
        pre_bias = simulate_allreduce(partials, reduce_op=ReduceOp.SUM)
        y_full = pre_bias + b
        self.assertEqual(tuple(y_full.shape), (4, 8))

        y_full.pow(2).sum().backward()

        dW_full = torch.cat([s.grad for s in W_shards], dim=1)
        assert_parity(dW_full, ref_dW, name="tp_row_dW")
        assert b.grad is not None
        assert_parity(b.grad, ref_db, name="tp_row_db")


if __name__ == "__main__":
    absltest.main()
