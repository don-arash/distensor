"""Tests for ring allreduce over TensorBuffer."""

from __future__ import annotations

import threading

import torch
from absl.testing import absltest

from distensor.node.server import TensorBuffer
from distensor.primitives import ReduceOp
from distensor.sync.ring_allreduce import ring_allreduce


class RingAllReduceTest(absltest.TestCase):
    def _run_allreduce(self, world_size: int, reduce_op: ReduceOp) -> list[torch.Tensor]:
        buffers = [TensorBuffer() for _ in range(world_size)]
        results: list[torch.Tensor | None] = [None for _ in range(world_size)]
        errors: list[Exception | None] = [None for _ in range(world_size)]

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
                local = torch.ones(8, dtype=torch.float32) * float(rank + 1)
                results[rank] = ring_allreduce(
                    local,
                    group_size=world_size,
                    my_rank=rank,
                    send_chunk=make_send(rank),
                    recv_chunk=make_recv(rank),
                    reduce_op=reduce_op,
                    sync_id="test_sync",
                    timeout_seconds=5.0,
                )
            except Exception as e:  # pragma: no cover - should not happen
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

    def test_ring_allreduce_sum(self) -> None:
        world_size = 4
        outs = self._run_allreduce(world_size=world_size, reduce_op=ReduceOp.SUM)
        expected = torch.ones(8) * sum(range(1, world_size + 1))
        for out in outs:
            self.assertTrue(torch.allclose(out, expected))

    def test_ring_allreduce_mean(self) -> None:
        world_size = 2
        outs = self._run_allreduce(world_size=world_size, reduce_op=ReduceOp.AVG)
        expected = torch.ones(8) * (1.0 + 2.0) / 2.0
        for out in outs:
            self.assertTrue(torch.allclose(out, expected))


if __name__ == "__main__":
    absltest.main()
