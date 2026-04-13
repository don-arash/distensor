"""Tests for DP gradient synchronization."""

import torch
from absl.testing import absltest

from distensor.sync.dp_sync import DPSyncExecutor, create_dp_sync_executor
from distensor.sync.groups import DPGroup, WorkerPosition


class TestDPSyncExecutor(absltest.TestCase):
    """Tests for DPSyncExecutor."""

    def test_single_replica_no_sync(self):
        workers = (WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),)
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)

        gradients = {"layer1.weight": torch.randn(10)}
        result = executor.sync_gradients(gradients)

        torch.testing.assert_close(result["layer1.weight"], gradients["layer1.weight"])

    def test_multi_replica_sync_simulation(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(4)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)

        # Local gradients for one replica
        local_grads = {"layer1.weight": torch.zeros(5)}

        # All gradients from all replicas (simulation)
        all_grads = {"layer1.weight": [torch.ones(5) * (i + 1) for i in range(4)]}

        result = executor.sync_gradients(local_grads, all_gradients=all_grads)

        # Sum of 1+2+3+4 = 10, divided by 4 = 2.5
        expected = torch.ones(5) * 2.5
        torch.testing.assert_close(result["layer1.weight"], expected)

    def test_dp_degree(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(8)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)
        self.assertEqual(executor.dp_degree, 8)

    def test_sync_tensor(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(4)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)

        all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
        result = executor.sync_tensor(torch.zeros(5), all_tensors=all_tensors)

        # Sum of 1+2+3+4 = 10, divided by 4 = 2.5
        expected = torch.ones(5) * 2.5
        torch.testing.assert_close(result, expected)

    def test_sync_tensor_no_average(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(4)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)

        all_tensors = [torch.ones(5) * (i + 1) for i in range(4)]
        result = executor.sync_tensor(torch.zeros(5), all_tensors=all_tensors, average=False)

        # Sum of 1+2+3+4 = 10, NOT divided
        expected = torch.ones(5) * 10
        torch.testing.assert_close(result, expected)

    def test_compute_global_grad_norm(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(2)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = DPSyncExecutor(dp_group=group)

        # Local gradients
        local_grads = {"layer1.weight": torch.ones(4)}

        # All gradients from all replicas
        all_grads = {"layer1.weight": [torch.ones(4), torch.ones(4) * 2]}

        norm = executor.compute_global_grad_norm(local_grads, all_gradients=all_grads)

        # Norm of [1,1,1,1] is 2, norm of [2,2,2,2] is 4
        # Sum of squared norms: 4 + 16 = 20
        # Global norm: sqrt(20) ≈ 4.47
        expected = (4 + 16) ** 0.5
        self.assertAlmostEqual(norm, expected, places=5)


class TestCreateDPSyncExecutor(absltest.TestCase):
    """Tests for create_dp_sync_executor factory."""

    def test_creates_executor(self):
        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0) for i in range(4)
        )
        group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)
        executor = create_dp_sync_executor(group, allreduce_op="ring")

        self.assertEqual(executor.dp_degree, 4)
        self.assertEqual(executor.algorithm, "ring")


class TestDPSyncExecutorDistributed(absltest.TestCase):
    """Test that DPSyncExecutor accepts p2p_managers for distributed mode."""

    def test_accepts_p2p_managers_and_tensor_buffer(self) -> None:
        from distensor.node.server import TensorBuffer

        workers = tuple(
            WorkerPosition(worker_id=f"w{i}", dp_rank=i, tp_rank=0, pp_stage=0)
            for i in range(2)
        )
        dp_group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)

        executor = DPSyncExecutor(
            dp_group=dp_group,
            p2p_managers={},
            my_rank=0,
            tensor_buffer=TensorBuffer(),
        )
        self.assertEqual(executor.dp_degree, 2)
        self.assertIsNotNone(executor.p2p_managers)


if __name__ == "__main__":
    absltest.main()
