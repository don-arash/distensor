"""Row-parallel distributed backward — `g` operator parity.

Pins the ADR-0011 invariant: the autograd Function wrapping the TP
AllReduce at row-parallel outputs (``_TPAllReduceFn``) must deliver

* forward = sum of per-rank partials (Megatron's ``g``),
* backward = identity passthrough of ``grad_output``,

so a distributed-style backward — one where each rank's output is a
tape-less tensor (as happens after P2P ``torch.load`` reconstruction) —
flows grads correctly into the sharded weight and the upstream input
shard. Without the Function wrap the path tested in the "bug" test
drops the tape and ``x.grad is None``.

Does **not** use the lockstep simulator: lockstep's shared-cat autograd
graph is what hid this bug originally (see ADR-0011 Context). The tests
here detach-and-clone per-rank tensors so only the Function carries
tape across the sum.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from absl.testing import absltest

from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.sync.tp_sync import _TPAllReduceFn
from distensor.testing import assert_parity, golden_input, set_deterministic


class _SumStubExecutor:
    """Stand-in for the distributed ``TPSyncExecutor``.

    Its ``allreduce`` returns the sum of a stored per-rank tensor list
    with every summand ``.detach().clone()``d — simulating the tape-loss
    the real P2P path incurs (``torch.load`` on bytes received over
    gRPC). The Function wrap is what then carries tape forward, and its
    identity backward routes ``grad_output`` back to the Function's own
    input argument on each rank.

    Each simulated "rank" constructs its own Function.apply call with
    its own live input tensor; the stub's stored list is shared so every
    rank's reduction sums over the same set of per-rank partials.
    """

    def __init__(self, rank_tensors: list[torch.Tensor]) -> None:
        self.rank_tensors = rank_tensors

    def allreduce(
        self,
        tensor: torch.Tensor,  # noqa: ARG002
        *,
        sync_id: str = "",  # noqa: ARG002
    ) -> torch.Tensor:
        return sum(t.detach().clone() for t in self.rank_tensors)


class TPAllReduceFnContractTest(absltest.TestCase):
    """Function-level contract: identity backward, forward produces grad_fn."""

    def test_backward_is_identity(self) -> None:
        set_deterministic()
        x = torch.randn(3, 4, requires_grad=True)
        # Two-rank stub where the "other rank" contributes zero, so forward
        # value equals x; isolates the backward check from forward arithmetic.
        other = torch.zeros_like(x)
        stub = _SumStubExecutor([x, other])

        y = _TPAllReduceFn.apply(x, stub, "test")
        self.assertIsNotNone(y.grad_fn, "Function wrap must carry grad tape forward")

        y.sum().backward()
        assert_parity(x.grad, torch.ones_like(x), name="row_allreduce_identity_backward")

    def test_raw_allreduce_path_has_no_tape(self) -> None:
        """Pins the bug shape: without the Function wrap, tape is dropped."""
        set_deterministic()
        x = torch.randn(3, 4, requires_grad=True)
        # Simulate the distributed AllReduce output: a tensor reconstructed
        # from bytes has no grad_fn and no requires_grad — exactly what the
        # P2P ``torch.load`` path produces.
        y_bytes = x.detach().clone() + torch.zeros_like(x)
        self.assertIsNone(y_bytes.grad_fn)
        self.assertFalse(
            y_bytes.requires_grad,
            "Test is vacuous: the tape-less path unexpectedly produced a live tensor. "
            "If the P2P reconstruction now preserves tape, _TPAllReduceFn is redundant.",
        )


class TPRowParallelDistributedBackwardTest(absltest.TestCase):
    """End-to-end: sharded row-parallel Linear + Function wrap ≡ single-device reference.

    Simulates two TP ranks in one process. Each rank's partial ``y_r`` is
    detached before the ``g``-operator sum, so only the Function provides
    the tape that lets backward flow into ``W_r`` and ``x_r``. This is
    the exact shape of the distributed bug before ADR-0011.
    """

    def test_sharded_grads_match_reference(self) -> None:
        set_deterministic()
        tp_degree = 2
        batch, seq, in_dim, out_dim = 2, 3, 8, 6

        x = golden_input((batch, seq, in_dim))
        W_full = golden_input((out_dim, in_dim))

        # --- Reference: single-device forward/backward. ---
        ref_x = x.detach().clone().requires_grad_(True)
        ref_W = torch.nn.Parameter(W_full.detach().clone())
        ref_y = F.linear(ref_x, ref_W)
        ref_y.pow(2).sum().backward()
        ref_dW = ref_W.grad.clone()
        ref_dx = ref_x.grad.clone()

        # --- Sharded: row-parallel split along dim=1 (input dim). ---
        W_shards = [
            torch.nn.Parameter(
                shard_tensor_for_tp_rank(
                    W_full.detach(), shard_dim=1, tp_rank=r, tp_degree=tp_degree
                ).clone()
            )
            for r in range(tp_degree)
        ]
        # x split along last dim matches the row-parallel convention (input-dim sharded).
        x_shards = [
            shard_tensor_for_tp_rank(
                x.detach(), shard_dim=x.dim() - 1, tp_rank=r, tp_degree=tp_degree
            )
            .clone()
            .requires_grad_(True)
            for r in range(tp_degree)
        ]

        # Per-rank forward.
        per_rank_y = [F.linear(x_shards[r], W_shards[r]) for r in range(tp_degree)]

        # Simulate each rank's own process: every rank applies the Function
        # to its own live per_rank_y[r]. The stub's sum is the "AllReduced"
        # value (tape-less, matching distributed P2P). The Function's
        # identity backward routes grad_output back to per_rank_y[r],
        # which flows into W_shards[r] and x_shards[r].
        stub = _SumStubExecutor(per_rank_y)
        for r in range(tp_degree):
            y_r = _TPAllReduceFn.apply(per_rank_y[r], stub, f"row_test_r{r}")
            y_r.pow(2).sum().backward()

        # Each rank holds a slice of dW along dim=1; concat reconstructs the reference.
        dW_concat = torch.cat([W_shards[r].grad for r in range(tp_degree)], dim=1)
        assert_parity(dW_concat, ref_dW, name="row_parallel_dW_concat")

        # Upstream input grad: reassemble by concat along the feature dim.
        dx_concat = torch.cat([x_shards[r].grad for r in range(tp_degree)], dim=-1)
        assert_parity(dx_concat, ref_dx, name="row_parallel_dx_concat")

    def test_without_function_wrap_upstream_grad_vanishes(self) -> None:
        """Negative control — reproduces the bug on the unfixed path."""
        set_deterministic()
        tp_degree = 2
        batch, seq, in_dim, out_dim = 2, 3, 8, 6

        x = golden_input((batch, seq, in_dim))
        W_full = golden_input((out_dim, in_dim))

        W_shards = [
            torch.nn.Parameter(
                shard_tensor_for_tp_rank(
                    W_full.detach(), shard_dim=1, tp_rank=r, tp_degree=tp_degree
                ).clone()
            )
            for r in range(tp_degree)
        ]
        x_shards = [
            shard_tensor_for_tp_rank(
                x.detach(), shard_dim=x.dim() - 1, tp_rank=r, tp_degree=tp_degree
            )
            .clone()
            .requires_grad_(True)
            for r in range(tp_degree)
        ]

        per_rank_y = [F.linear(x_shards[r], W_shards[r]) for r in range(tp_degree)]
        # Bug shape: the distributed AllReduce reconstructs its output from
        # P2P bytes — no grad_fn, no requires_grad. Attempting to build a loss
        # from this tensor and calling backward cannot reach W_shards / x_shards.
        y_buggy = sum(t.detach().clone() for t in per_rank_y)
        self.assertIsNone(y_buggy.grad_fn)
        self.assertFalse(y_buggy.requires_grad)
        for r in range(tp_degree):
            self.assertIsNone(
                x_shards[r].grad,
                f"rank {r} x.grad must be None on the unfixed path "
                "(this test pins the pre-ADR-0011 bug shape)",
            )


if __name__ == "__main__":
    absltest.main()
