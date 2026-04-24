"""Collective primitives vs hand-computed reference.

Every test here feeds hard-coded 8x8 inputs through the simulation path
of a collective and checks the result against a naive torch reference
(sum / concat / per-rank chunk). No randomness, no distributed runtime
— these are the ground-truth unit checks the higher-level parity tests
lean on.
"""

from __future__ import annotations

import torch
from absl.testing import absltest

from distensor.primitives import ReduceOp
from distensor.testing import (
    assert_parity,
    simulate_allgather,
    simulate_allreduce,
    simulate_reducescatter,
)


def _rank_tensor(rank: int, shape: tuple[int, ...] = (8, 8)) -> torch.Tensor:
    """Produce a distinctive but fully-deterministic rank-local tensor.

    Each element encodes the rank so reduction errors are easy to spot:
    ``rank * 100 + flat_index``.
    """
    numel = 1
    for dim in shape:
        numel *= dim
    base = torch.arange(numel, dtype=torch.float32).reshape(shape)
    return base + rank * 100.0


class PrimitivesParityTest(absltest.TestCase):
    def test_allreduce_sum_world_4(self) -> None:
        tensors = [_rank_tensor(r) for r in range(4)]
        expected = torch.stack(tensors).sum(dim=0)
        result = simulate_allreduce(tensors, reduce_op=ReduceOp.SUM)
        assert_parity(result, expected, name="allreduce_sum_w4")

    def test_allreduce_avg_world_4(self) -> None:
        tensors = [_rank_tensor(r) for r in range(4)]
        expected = torch.stack(tensors).mean(dim=0)
        result = simulate_allreduce(tensors, reduce_op=ReduceOp.AVG)
        assert_parity(result, expected, name="allreduce_avg_w4")

    def test_allreduce_dp_average_is_sum_over_degree(self) -> None:
        # Mirrors DPSyncExecutor.sync_gradients: SUM then /dp_degree.
        tensors = [_rank_tensor(r) for r in range(2)]
        summed = simulate_allreduce(tensors, reduce_op=ReduceOp.SUM)
        averaged = summed / 2
        expected = torch.stack(tensors).mean(dim=0)
        assert_parity(averaged, expected, name="dp_sum_then_div")

    def test_allgather_concat_rows(self) -> None:
        # Each rank contributes a 4x8 shard; gather along dim=0 → 16x8.
        shards = [_rank_tensor(r, shape=(4, 8)) for r in range(4)]
        expected = torch.cat(shards, dim=0)
        result = simulate_allgather(shards)
        self.assertEqual(tuple(result.shape), (16, 8))
        assert_parity(result, expected, name="allgather_dim0")

    def test_reducescatter_sum_chunks(self) -> None:
        # World=4; each rank provides full 16x8; reduced 16x8 is split into
        # 4 chunks along dim=0 so each rank receives a 4x8 piece.
        full = [_rank_tensor(r, shape=(16, 8)) for r in range(4)]
        reduced = torch.stack(full).sum(dim=0)
        expected_chunks = list(torch.chunk(reduced, 4, dim=0))
        result_chunks = simulate_reducescatter(full, reduce_op=ReduceOp.SUM)
        self.assertEqual(len(result_chunks), 4)
        for rank in range(4):
            assert_parity(
                result_chunks[rank],
                expected_chunks[rank],
                name=f"reducescatter_rank{rank}",
            )

    def test_allreduce_world_1_passthrough(self) -> None:
        # Degenerate case must still round-trip exactly.
        t = _rank_tensor(0)
        result = simulate_allreduce([t])
        assert_parity(result, t, name="allreduce_w1")


if __name__ == "__main__":
    absltest.main()
