"""Tests for distributed TP AllGather via TensorBuffer.

These tests avoid gRPC by using a small in-memory fake P2P manager that stores
incoming shards in the target rank's TensorBuffer.
"""

from __future__ import annotations

import threading

import torch
from absl.testing import absltest

from distensor.node.server import TensorBuffer
from distensor.sync.groups import TPGroup, WorkerPosition
from distensor.sync.tp_sync import TPSyncExecutor


class _Ack:
    def __init__(self, success: bool) -> None:
        self.success = success


class _FakeP2PClient:
    def __init__(self, target_buffer: TensorBuffer) -> None:
        self._target_buffer = target_buffer

    def transfer_tensor(self, request) -> _Ack:
        # Only the fields used by TPSyncExecutor._distributed_allgather matter here.
        self._target_buffer.store_allgather_chunk(
            sync_id=request.sync_id,
            rank=int(request.micro_batch_id),
            data=request.tensor_data,
        )
        return _Ack(success=True)


class _FakeClientManager:
    def __init__(self, target_buffer: TensorBuffer) -> None:
        self.p2p = _FakeP2PClient(target_buffer)


def _make_tp_group(world_size: int) -> TPGroup:
    workers = tuple(
        WorkerPosition(worker_id=f"w{rank}", dp_rank=0, tp_rank=rank, pp_stage=0)
        for rank in range(world_size)
    )
    return TPGroup(dp_rank=0, pp_stage=0, workers=workers)


class TPAllGatherTest(absltest.TestCase):
    def test_distributed_allgather_success(self) -> None:
        world_size = 4
        buffers = [TensorBuffer() for _ in range(world_size)]
        group = _make_tp_group(world_size)

        executors: list[TPSyncExecutor] = []
        for rank in range(world_size):
            managers = {
                peer: _FakeClientManager(buffers[peer])
                for peer in range(world_size)
                if peer != rank
            }
            executors.append(
                TPSyncExecutor(
                    tp_group=group, p2p_managers=managers, my_rank=rank, tensor_buffer=buffers[rank]
                )
            )

        results: list[torch.Tensor | None] = [None] * world_size
        errors: list[Exception | None] = [None] * world_size
        sync_id = "test_tp_allgather"

        def run_rank(rank: int) -> None:
            try:
                local = torch.full((1, 3), float(rank), dtype=torch.float32)
                results[rank] = executors[rank].allgather(
                    local, gather_dim=0, sync_id=sync_id, timeout_seconds=2.0
                )
            except Exception as e:  # pragma: no cover
                errors[rank] = e

        threads = [
            threading.Thread(target=run_rank, args=(r,), daemon=True) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        for e in errors:
            if e is not None:
                raise e

        expected = torch.cat(
            [torch.full((1, 3), float(r), dtype=torch.float32) for r in range(world_size)],
            dim=0,
        )
        for out in results:
            self.assertIsNotNone(out)
            self.assertTrue(torch.allclose(out, expected))

    def test_distributed_allgather_missing_manager_raises(self) -> None:
        world_size = 2
        buffers = [TensorBuffer() for _ in range(world_size)]
        group = _make_tp_group(world_size)

        # Rank 0 missing manager for rank 1 (required peer).
        executor = TPSyncExecutor(
            tp_group=group,
            p2p_managers={},
            my_rank=0,
            tensor_buffer=buffers[0],
        )
        with self.assertRaisesRegex(RuntimeError, "Missing p2p manager"):
            executor.allgather(
                torch.ones((1, 2)), gather_dim=0, sync_id="missing_manager", timeout_seconds=0.1
            )

    def test_distributed_allgather_timeout_raises(self) -> None:
        world_size = 2
        buffers = [TensorBuffer() for _ in range(world_size)]
        group = _make_tp_group(world_size)

        # Only run rank 0; rank 1 never sends, so rank 0 should time out waiting.
        managers = {1: _FakeClientManager(buffers[1])}
        executor = TPSyncExecutor(
            tp_group=group,
            p2p_managers=managers,
            my_rank=0,
            tensor_buffer=buffers[0],
        )
        with self.assertRaises(TimeoutError):
            executor.allgather(
                torch.ones((1, 2), dtype=torch.float32),
                gather_dim=0,
                sync_id="timeout_test",
                timeout_seconds=0.1,
            )


    def test_concurrent_sync_ids_no_cross_contamination(self) -> None:
        """Test that concurrent allgather ops with different sync_ids don't interfere."""
        world_size = 2
        buffers = [TensorBuffer() for _ in range(world_size)]
        group = _make_tp_group(world_size)

        executors: list[TPSyncExecutor] = []
        for rank in range(world_size):
            managers = {
                peer: _FakeClientManager(buffers[peer])
                for peer in range(world_size)
                if peer != rank
            }
            executors.append(
                TPSyncExecutor(
                    tp_group=group,
                    p2p_managers=managers,
                    my_rank=rank,
                    tensor_buffer=buffers[rank],
                )
            )

        results_a: list[torch.Tensor | None] = [None] * world_size
        results_b: list[torch.Tensor | None] = [None] * world_size
        errors: list[Exception | None] = [None] * world_size * 2

        def run_sync(rank: int, sync_id: str, value: float, results: list) -> None:
            try:
                local = torch.full((1, 4), value, dtype=torch.float32)
                results[rank] = executors[rank].allgather(
                    local, gather_dim=0, sync_id=sync_id, timeout_seconds=3.0
                )
            except Exception as e:
                errors.append(e)

        threads = []
        for rank in range(world_size):
            threads.append(
                threading.Thread(
                    target=run_sync,
                    args=(rank, "sync_a", float(rank) + 10.0, results_a),
                    daemon=True,
                )
            )
            threads.append(
                threading.Thread(
                    target=run_sync,
                    args=(rank, "sync_b", float(rank) + 20.0, results_b),
                    daemon=True,
                )
            )

        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        for e in errors:
            if e is not None:
                raise e

        # Verify sync_a results
        expected_a = torch.cat(
            [torch.full((1, 4), float(r) + 10.0, dtype=torch.float32) for r in range(world_size)],
            dim=0,
        )
        for out in results_a:
            self.assertIsNotNone(out)
            self.assertTrue(torch.allclose(out, expected_a))

        # Verify sync_b results
        expected_b = torch.cat(
            [torch.full((1, 4), float(r) + 20.0, dtype=torch.float32) for r in range(world_size)],
            dim=0,
        )
        for out in results_b:
            self.assertIsNotNone(out)
            self.assertTrue(torch.allclose(out, expected_b))


if __name__ == "__main__":
    absltest.main()
