"""Tests for ring reduce-scatter over TensorBuffer."""

from __future__ import annotations

import threading

import torch
from absl.testing import absltest

from distensor.node.server import TensorBuffer
from distensor.primitives import ReduceOp
from distensor.sync.ring_reducescatter import ring_reducescatter


class RingReduceScatterTest(absltest.TestCase):
    """Numerical correctness tests for ring_reducescatter."""

    def _run_reducescatter(
        self,
        tensors: list[torch.Tensor],
        reduce_op: ReduceOp = ReduceOp.SUM,
        sync_id: str = "test_rs",
    ) -> list[torch.Tensor]:
        """Run reduce-scatter across ranks using in-memory TensorBuffers."""
        world_size = len(tensors)
        buffers = [TensorBuffer() for _ in range(world_size)]
        results: list[torch.Tensor | None] = [None] * world_size
        errors: list[Exception | None] = [None] * world_size

        def make_send(rank: int):
            del rank

            def send_chunk(
                target_rank: int, chunk_sync_id: str, payload: bytes, micro_batch_id: int
            ):
                del micro_batch_id
                buffers[target_rank].add_allreduce_chunk(chunk_sync_id, payload)

            return send_chunk

        def make_recv(rank: int):
            def recv_chunk(chunk_sync_id: str, timeout_seconds: float) -> bytes | None:
                return buffers[rank].get_allreduce_chunk(chunk_sync_id, timeout=timeout_seconds)

            return recv_chunk

        def run_rank(rank: int) -> None:
            try:
                results[rank] = ring_reducescatter(
                    tensors[rank],
                    group_size=world_size,
                    my_rank=rank,
                    send_chunk=make_send(rank),
                    recv_chunk=make_recv(rank),
                    reduce_op=reduce_op,
                    sync_id=sync_id,
                    timeout_seconds=5.0,
                )
            except Exception as e:  # pragma: no cover
                errors[rank] = e

        threads = [
            threading.Thread(target=run_rank, args=(r,), daemon=True) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        for e in errors:
            if e is not None:
                raise e

        out = [r for r in results if r is not None]
        self.assertLen(out, world_size)
        return out  # type: ignore[return-value]

    def test_numerical_correctness_4_ranks(self) -> None:
        """4 ranks, each with a known tensor. Verify exact reduced shards."""
        world_size = 4
        # Each rank contributes a tensor of 8 elements: rank 0 -> [1,1,...], rank 1 -> [2,2,...], etc.
        tensors = [
            torch.full((8,), float(rank + 1), dtype=torch.float32) for rank in range(world_size)
        ]

        results = self._run_reducescatter(tensors, reduce_op=ReduceOp.SUM)

        # SUM across all ranks: 1+2+3+4 = 10 for every element.
        # Each rank gets a 2-element shard (8 / 4 = 2), all values = 10.
        for rank, shard in enumerate(results):
            self.assertEqual(shard.shape, (2,), f"rank {rank}: wrong shard shape")
            expected = torch.full((2,), 10.0, dtype=torch.float32)
            self.assertTrue(
                torch.equal(shard, expected),
                f"rank {rank}: expected {expected} but got {shard}",
            )

    def test_numerical_correctness_nonuniform_values(self) -> None:
        """4 ranks with distinct per-element values for stronger verification."""
        world_size = 4
        # rank i contributes [i*4, i*4+1, i*4+2, i*4+3]
        tensors = [
            torch.arange(rank * world_size, rank * world_size + world_size, dtype=torch.float32)
            for rank in range(world_size)
        ]

        results = self._run_reducescatter(tensors, reduce_op=ReduceOp.SUM)

        # Full summed tensor: element j = sum over ranks of (rank*4 + j)
        # = j*4 + (0+1+2+3)*4 + sum(j for all ranks at position j)
        # Actually: tensor[rank][j] = rank*4 + j, so sum[j] = sum_{r=0}^{3}(r*4 + j) = 4*6 + 4*j = 24 + 4j
        full_sum = torch.zeros(world_size, dtype=torch.float32)
        for rank in range(world_size):
            full_sum += tensors[rank]

        # After the ring reduce-scatter, rank i holds chunk (i+1) % world_size.
        for rank, shard in enumerate(results):
            expected_chunk = (rank + 1) % world_size
            self.assertEqual(shard.numel(), 1)
            self.assertEqual(shard.item(), full_sum[expected_chunk].item())

    def test_avg_reduce_op(self) -> None:
        """Verify AVG reduces correctly."""
        world_size = 4
        tensors = [
            torch.full((4,), float(rank + 1), dtype=torch.float32) for rank in range(world_size)
        ]

        results = self._run_reducescatter(tensors, reduce_op=ReduceOp.AVG)

        # AVG = SUM / world_size = 10 / 4 = 2.5
        for rank, shard in enumerate(results):
            expected = torch.full((1,), 2.5, dtype=torch.float32)
            self.assertTrue(torch.allclose(shard, expected), f"rank {rank}: got {shard}")


if __name__ == "__main__":
    absltest.main()
