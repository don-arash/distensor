"""Tests for SyncCoordinator."""

import torch
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import Shard, TensorParallelSpec
from distensor.sync.coordinator import SyncCoordinator, create_sync_coordinator
from distensor.sync.groups import WorkerTopology


class TestSyncCoordinator(absltest.TestCase):
    """Tests for SyncCoordinator."""

    def test_dp_only_configuration(self):
        config = ParallelConfig(data_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        coord = create_sync_coordinator(worker_ids, config)

        self.assertEqual(coord.dp_degree, 4)
        self.assertEqual(coord.tp_degree, 1)
        self.assertEqual(coord.pp_degree, 1)
        self.assertEqual(coord.total_workers, 4)

    def test_tp_only_configuration(self):
        spec = TensorParallelSpec(
            {"layers.*.self_attn.o_proj.weight": Shard(dim=1)}
        )
        config = ParallelConfig(tensor_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        coord = create_sync_coordinator(worker_ids, config, tensor_parallel_spec=spec)

        self.assertEqual(coord.dp_degree, 1)
        self.assertEqual(coord.tp_degree, 4)
        self.assertEqual(coord.pp_degree, 1)

    def test_pp_only_configuration(self):
        config = ParallelConfig(pipeline_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        coord = create_sync_coordinator(worker_ids, config)

        self.assertEqual(coord.dp_degree, 1)
        self.assertEqual(coord.tp_degree, 1)
        self.assertEqual(coord.pp_degree, 4)

    def test_full_4d_configuration(self):
        spec = TensorParallelSpec(
            {"layers.*.self_attn.o_proj.weight": Shard(dim=1)}
        )
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        coord = create_sync_coordinator(worker_ids, config, tensor_parallel_spec=spec)

        self.assertEqual(coord.dp_degree, 2)
        self.assertEqual(coord.tp_degree, 2)
        self.assertEqual(coord.pp_degree, 2)
        self.assertEqual(coord.total_workers, 8)

    def test_tp_without_spec_raises(self):
        config = ParallelConfig(tensor_parallel=2)
        worker_ids = ["w0", "w1"]
        with self.assertRaises(ConfigurationError):
            create_sync_coordinator(worker_ids, config)

    def test_config_mismatch_raises(self):
        config1 = ParallelConfig(data_parallel=4)
        config2 = ParallelConfig(data_parallel=2)  # Different config
        worker_ids = [f"w{i}" for i in range(4)]
        topology = WorkerTopology.from_worker_ids(worker_ids, config1)

        with self.assertRaises(ConfigurationError):
            SyncCoordinator(topology=topology, parallel_config=config2)


class TestSyncCoordinatorTP(absltest.TestCase):
    """Tests for TP synchronization."""

    def setUp(self):
        self.spec = TensorParallelSpec(
            {
                "layers.*.self_attn.o_proj.weight": Shard(dim=1),
                "layers.*.mlp.down_proj.weight": Shard(dim=1),
            }
        )
        self.config = ParallelConfig(data_parallel=2, tensor_parallel=2)
        self.worker_ids = [f"w{i}" for i in range(4)]
        self.coord = create_sync_coordinator(
            self.worker_ids, self.config, tensor_parallel_spec=self.spec
        )

    def test_tp_sync_points_detected(self):
        points = self.coord.tp_sync_points
        self.assertEqual(len(points), 2)

    def test_is_tp_sync_point(self):
        self.assertTrue(self.coord.is_tp_sync_point("layers.0.self_attn.o_proj"))
        self.assertTrue(self.coord.is_tp_sync_point("layers.5.mlp.down_proj"))
        self.assertFalse(self.coord.is_tp_sync_point("layers.0.self_attn.q_proj"))

    def test_tp_allreduce_simulation(self):
        all_tensors = [torch.ones(5) * (i + 1) for i in range(2)]
        result = self.coord.tp_allreduce(
            torch.zeros(5),
            dp_rank=0,
            pp_stage=0,
            all_tensors=all_tensors,
        )

        # Sum of 1+2 = 3
        expected = torch.ones(5) * 3
        torch.testing.assert_close(result, expected)

    def test_get_tp_executor(self):
        executor = self.coord.get_tp_executor(dp_rank=0, pp_stage=0)
        self.assertIsNotNone(executor)
        self.assertEqual(executor.tp_degree, 2)


class TestSyncCoordinatorPP(absltest.TestCase):
    """Tests for PP transfer."""

    def setUp(self):
        self.config = ParallelConfig(pipeline_parallel=4)
        self.worker_ids = [f"w{i}" for i in range(4)]
        self.coord = create_sync_coordinator(self.worker_ids, self.config)

    def test_get_pp_executor(self):
        executor = self.coord.get_pp_executor(dp_rank=0, stage_id=1)
        self.assertIsNotNone(executor)
        self.assertEqual(executor.stage_id, 1)

    def test_pp_send_stores_in_buffer(self):
        tensor = torch.randn(10)
        self.coord.pp_send_activation(
            tensor, micro_batch_id=0, dp_rank=0, stage_id=0
        )

        # Verify stored in executor's buffer
        executor = self.coord.get_pp_executor(dp_rank=0, stage_id=0)
        self.assertIsNotNone(executor)
        stored = executor.buffer.get_activation(0)
        self.assertIsNotNone(stored)
        torch.testing.assert_close(stored, tensor)

    def test_clear_pp_buffers(self):
        tensor = torch.randn(10)
        self.coord.pp_send_activation(
            tensor, micro_batch_id=0, dp_rank=0, stage_id=0
        )
        self.coord.clear_pp_buffers()

        executor = self.coord.get_pp_executor(dp_rank=0, stage_id=0)
        self.assertIsNotNone(executor)
        self.assertEqual(executor.buffer.num_activations, 0)


class TestSyncCoordinatorDP(absltest.TestCase):
    """Tests for DP synchronization."""

    def setUp(self):
        self.config = ParallelConfig(data_parallel=4)
        self.worker_ids = [f"w{i}" for i in range(4)]
        self.coord = create_sync_coordinator(self.worker_ids, self.config)

    def test_get_dp_executor(self):
        executor = self.coord.get_dp_executor(tp_rank=0, pp_stage=0)
        self.assertIsNotNone(executor)
        self.assertEqual(executor.dp_degree, 4)

    def test_dp_sync_gradients_simulation(self):
        local_grads = {"layer1.weight": torch.zeros(5)}
        all_grads = {
            "layer1.weight": [torch.ones(5) * (i + 1) for i in range(4)]
        }

        result = self.coord.dp_sync_gradients(
            local_grads,
            tp_rank=0,
            pp_stage=0,
            all_gradients=all_grads,
        )

        # Sum of 1+2+3+4 = 10, divided by 4 = 2.5
        expected = torch.ones(5) * 2.5
        torch.testing.assert_close(result["layer1.weight"], expected)

    def test_dp_compute_global_grad_norm(self):
        local_grads = {"layer1.weight": torch.ones(4)}
        all_grads = {
            "layer1.weight": [torch.ones(4), torch.ones(4) * 2, torch.ones(4), torch.ones(4)]
        }

        norm = self.coord.dp_compute_global_grad_norm(
            local_grads,
            tp_rank=0,
            pp_stage=0,
            all_gradients=all_grads,
        )

        # Norms: 2, 4, 2, 2 -> squared: 4, 16, 4, 4 -> sum: 28 -> sqrt: ~5.29
        expected = 28 ** 0.5
        self.assertAlmostEqual(norm, expected, places=5)


class TestSyncCoordinatorUtilities(absltest.TestCase):
    """Tests for coordinator utilities."""

    def test_summary(self):
        spec = TensorParallelSpec(
            {"layers.*.self_attn.o_proj.weight": Shard(dim=1)}
        )
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        coord = create_sync_coordinator(worker_ids, config, tensor_parallel_spec=spec)

        summary = coord.summary()
        self.assertIn("Data Parallel (DP):     2", summary)
        self.assertIn("Tensor Parallel (TP):   2", summary)
        self.assertIn("Pipeline Parallel (PP): 2", summary)
        self.assertIn("Total Workers:          8", summary)

    def test_to_dict(self):
        config = ParallelConfig(data_parallel=4)
        worker_ids = [f"w{i}" for i in range(4)]
        coord = create_sync_coordinator(worker_ids, config)

        d = coord.to_dict()
        self.assertIn("parallel_config", d)
        self.assertIn("topology", d)
        # DP groups are keyed by (tp_rank, pp_stage), so with TP=1, PP=1 there's 1 group
        self.assertEqual(d["dp_executors"], 1)

    def test_repr(self):
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        worker_ids = [f"w{i}" for i in range(8)]
        spec = TensorParallelSpec(
            {"layers.*.self_attn.o_proj.weight": Shard(dim=1)}
        )
        coord = create_sync_coordinator(worker_ids, config, tensor_parallel_spec=spec)

        repr_str = repr(coord)
        self.assertIn("DP=2", repr_str)
        self.assertIn("TP=2", repr_str)
        self.assertIn("PP=2", repr_str)
        self.assertIn("workers=8", repr_str)


if __name__ == "__main__":
    absltest.main()

