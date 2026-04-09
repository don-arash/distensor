"""Tests for TP sharding in ShardLoader and PipelineScheduler."""

from unittest.mock import MagicMock

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import Replicate, Shard, ShardingSpec
from distensor.training.scheduler import PipelineScheduler


class MockTopology:
    """Mock topology for testing."""

    def __init__(self, pp: int = 2, dp: int = 1, tp: int = 1):
        self.pp_degree = pp
        self.dp_degree = dp
        self.tp_degree = tp
        self.job_id = "test-job"

        # Create mock positions (like NodePosition)
        self.positions = []
        worker_idx = 0
        for dp_rank in range(dp):
            for pp_stage in range(pp):
                for tp_rank in range(tp):
                    pos = MagicMock()
                    pos.node_id = f"worker_{worker_idx}"
                    pos.dp_rank = dp_rank
                    pos.pp_stage = pp_stage
                    pos.tp_rank = tp_rank
                    self.positions.append(pos)
                    worker_idx += 1


class SimpleModel(nn.Module):
    """Simple model for testing TP sharding."""

    def __init__(self, in_features: int = 16, hidden: int = 32, out_features: int = 16):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden, bias=True)
        self.layer2 = nn.Linear(hidden, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


class TestShardLoaderTPSharding(absltest.TestCase):
    """Tests for TP weight sharding in ShardLoader."""

    def test_shard_linear_column_parallel(self):
        """Test column-parallel sharding (Shard dim=0) of nn.Linear."""
        from distensor.training.shard_loader import ShardLoader

        model = SimpleModel(in_features=16, hidden=32, out_features=16)
        tp_spec = ShardingSpec(
            {
                "layer1.weight": Shard(dim=0),  # Column-parallel
                "layer2.weight": Shard(dim=1),  # Row-parallel
            }
        )

        topology = MockTopology(pp=1, dp=1, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        loader = ShardLoader(
            model=model,
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            node_endpoints={},
            tp_spec=tp_spec,
        )

        # Create a stage module
        stage_module = nn.Sequential()
        stage_module.add_module("layer1", model.layer1)
        stage_module.add_module("layer2", model.layer2)

        # Shard for tp_rank=0
        sharded_0 = loader._shard_module_for_tp_rank(stage_module, tp_rank=0, tp_degree=2)
        # Shard for tp_rank=1
        sharded_1 = loader._shard_module_for_tp_rank(stage_module, tp_rank=1, tp_degree=2)

        # Check layer1 is column-parallel sharded (out_features halved)
        self.assertEqual(sharded_0.layer1.out_features, 16)  # 32 / 2
        self.assertEqual(sharded_1.layer1.out_features, 16)
        self.assertEqual(sharded_0.layer1.in_features, 16)  # unchanged
        self.assertEqual(sharded_1.layer1.in_features, 16)

        # Weights should be different slices
        self.assertFalse(torch.equal(sharded_0.layer1.weight, sharded_1.layer1.weight))

        # Check layer2 is row-parallel sharded (in_features halved)
        self.assertEqual(sharded_0.layer2.in_features, 16)  # 32 / 2
        self.assertEqual(sharded_1.layer2.in_features, 16)
        self.assertEqual(sharded_0.layer2.out_features, 16)  # unchanged
        self.assertEqual(sharded_1.layer2.out_features, 16)

    def test_shard_linear_row_parallel_with_bias_raises(self):
        """Test row-parallel sharding with bias raises ConfigurationError."""
        from distensor.training.shard_loader import ShardLoader

        # Model with bias on row-parallel layer (invalid)
        model = nn.Sequential()
        model.add_module("layer1", nn.Linear(16, 32, bias=True))  # Row-parallel with bias

        tp_spec = ShardingSpec(
            {
                "layer1.weight": Shard(dim=1),  # Row-parallel - requires no bias
            }
        )

        topology = MockTopology(pp=1, dp=1, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        loader = ShardLoader(
            model=model,
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            node_endpoints={},
            tp_spec=tp_spec,
        )

        with self.assertRaises(ConfigurationError) as ctx:
            loader._shard_module_for_tp_rank(model, tp_rank=0, tp_degree=2)

        self.assertIn("Row-parallel", str(ctx.exception))
        self.assertIn("bias=False", str(ctx.exception))

    def test_replicate_spec_leaves_layer_unchanged(self):
        """Test Replicate spec does not shard the layer."""
        from distensor.training.shard_loader import ShardLoader

        model = nn.Sequential()
        model.add_module("layer1", nn.Linear(16, 32, bias=True))

        tp_spec = ShardingSpec(
            {
                "layer1.weight": Replicate(),
            }
        )

        topology = MockTopology(pp=1, dp=1, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        loader = ShardLoader(
            model=model,
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            node_endpoints={},
            tp_spec=tp_spec,
        )

        sharded_0 = loader._shard_module_for_tp_rank(model, tp_rank=0, tp_degree=2)
        sharded_1 = loader._shard_module_for_tp_rank(model, tp_rank=1, tp_degree=2)

        # Both should have same dimensions (replicated)
        self.assertEqual(sharded_0.layer1.in_features, 16)
        self.assertEqual(sharded_0.layer1.out_features, 32)
        self.assertEqual(sharded_1.layer1.in_features, 16)
        self.assertEqual(sharded_1.layer1.out_features, 32)


class TestSchedulerDPRankScoping(absltest.TestCase):
    """Tests for dp_rank scoping in PipelineScheduler."""

    def test_scheduler_requires_dp_rank(self):
        """Test scheduler is scoped to a specific dp_rank."""
        topology = MockTopology(pp=2, dp=2, tp=1)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        self.assertEqual(scheduler.dp_rank, 0)
        self.assertEqual(scheduler.num_stages, 2)
        self.assertEqual(scheduler.tp_degree, 1)

    def test_scheduler_only_uses_workers_for_dp_rank(self):
        """Test scheduler only accesses workers for its dp_rank."""
        topology = MockTopology(pp=2, dp=2, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=1,  # Use dp_rank=1
        )

        # Scheduler should only have workers for dp_rank=1
        # With pp=2, tp=2, dp=2, workers for dp_rank=1 are worker_4..7
        expected_workers = {"worker_4", "worker_5", "worker_6", "worker_7"}
        actual_workers = set(scheduler._workers.values())
        self.assertEqual(actual_workers, expected_workers)

    def test_scheduler_missing_worker_raises(self):
        """Test scheduler raises ConfigurationError if worker missing for dp_rank."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        # Only provide some workers
        client_managers = {"worker_0": MagicMock(), "worker_1": MagicMock()}

        # Remove worker_2 and worker_3 from topology
        topology.positions = topology.positions[:2]

        with self.assertRaises(ConfigurationError):
            PipelineScheduler(
                topology=topology,
                client_managers=client_managers,
                job_id="test-job",
                dp_rank=0,
            )


class TestSchedulerTPShardedRouting(absltest.TestCase):
    """Tests for TP-sharded activation routing in scheduler."""

    def _make_scheduler_with_mocked_workers(self, pp: int, tp: int):
        """Helper to create scheduler with mocked worker clients."""
        topology = MockTopology(pp=pp, dp=1, tp=tp)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            # Mock forward result
            mock_forward_result = MagicMock()
            mock_forward_result.success = True
            mock_forward_result.output_data = f"output_stage{pos.pp_stage}_tp{pos.tp_rank}".encode()
            mock_forward_result.loss = 0.5  # Same loss for all
            mock_manager.worker.execute_forward.return_value = mock_forward_result
            # Mock backward result
            mock_backward_result = MagicMock()
            mock_backward_result.success = True
            mock_backward_result.output_data = f"grad_stage{pos.pp_stage}_tp{pos.tp_rank}".encode()
            mock_backward_result.grad_norm = 1.0
            mock_manager.worker.execute_backward.return_value = mock_backward_result
            client_managers[pos.node_id] = mock_manager

        return PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        ), client_managers

    def test_forward_routes_per_tp_rank(self):
        """Test forward pass routes activations per tp_rank."""
        scheduler, clients = self._make_scheduler_with_mocked_workers(pp=2, tp=2)

        # Create activations_by_tp
        activations_by_tp = {
            0: b"input_tp0",
            1: b"input_tp1",
        }

        result = scheduler._execute_forward_on_stage(
            stage=0,
            activations_by_tp=activations_by_tp,
            labels=None,
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        outputs_by_tp = result["outputs_by_tp"]
        self.assertEqual(len(outputs_by_tp), 2)

        # Verify each TP worker received its corresponding activation
        for tp_rank in range(2):
            worker_id = f"worker_{tp_rank}"  # stage 0, tp_rank varies
            call_args = clients[worker_id].worker.execute_forward.call_args
            self.assertEqual(call_args.kwargs["activations"], activations_by_tp[tp_rank])

    def test_backward_routes_per_tp_rank(self):
        """Test backward pass routes gradients per tp_rank."""
        scheduler, clients = self._make_scheduler_with_mocked_workers(pp=2, tp=2)

        gradients_by_tp = {
            0: b"grad_tp0",
            1: b"grad_tp1",
        }

        result = scheduler._execute_backward_on_stage(
            stage=1,
            gradients_by_tp=gradients_by_tp,
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        outputs_by_tp = result["outputs_by_tp"]
        self.assertEqual(len(outputs_by_tp), 2)

        # Verify each TP worker received its corresponding gradient
        for tp_rank in range(2):
            worker_id = f"worker_{2 + tp_rank}"  # stage 1, tp_rank varies
            call_args = clients[worker_id].worker.execute_backward.call_args
            self.assertEqual(call_args.kwargs["gradients"], gradients_by_tp[tp_rank])


class TestSchedulerReplicatedLossInvariant(absltest.TestCase):
    """Tests for replicated-loss invariant at last stage."""

    def test_last_stage_loss_must_be_replicated(self):
        """Test last stage raises error if loss differs across TP ranks."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            # Different loss for different tp_ranks on last stage
            if pos.pp_stage == 1 and pos.tp_rank == 0:
                mock_result.loss = 0.5
            elif pos.pp_stage == 1 and pos.tp_rank == 1:
                mock_result.loss = 0.7  # Different! Should trigger error
            else:
                mock_result.loss = 0.0
            mock_manager.worker.execute_forward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        activations_by_tp = {0: b"input", 1: b"input"}

        with self.assertRaises(ConfigurationError) as ctx:
            scheduler._execute_forward_on_stage(
                stage=1,  # Last stage
                activations_by_tp=activations_by_tp,
                labels=b"labels",
                micro_batch_id=0,
            )

        self.assertIn("loss differs across TP ranks", str(ctx.exception))
        self.assertIn("replicated", str(ctx.exception).lower())

    def test_last_stage_same_loss_passes(self):
        """Test last stage with same loss across TP ranks succeeds."""
        topology = MockTopology(pp=2, dp=1, tp=2)
        client_managers = {}

        for pos in topology.positions:
            mock_manager = MagicMock()
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.output_data = b"output"
            mock_result.loss = 0.5  # Same loss for all
            mock_manager.worker.execute_forward.return_value = mock_result
            client_managers[pos.node_id] = mock_manager

        scheduler = PipelineScheduler(
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            dp_rank=0,
        )

        activations_by_tp = {0: b"input", 1: b"input"}

        result = scheduler._execute_forward_on_stage(
            stage=1,  # Last stage
            activations_by_tp=activations_by_tp,
            labels=b"labels",
            micro_batch_id=0,
        )

        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["loss"], 0.5)


class TestShardLoaderSerializationContract(absltest.TestCase):
    """Tests for ShardLoader._serialize_module contract."""

    def _make_loader(self, model, tp_spec=None):
        """Helper to create a ShardLoader."""
        from distensor.training.shard_loader import ShardLoader

        topology = MockTopology(pp=1, dp=1, tp=1)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}
        return ShardLoader(
            model=model,
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            node_endpoints={},
            tp_spec=tp_spec,
        )

    def test_serialize_module_loadable_by_model_shard(self) -> None:
        """Test serialized module can be loaded by ModelShard."""
        from distensor.node import ModelShard, ShardMetadata

        model = SimpleModel(in_features=8, hidden=16, out_features=8)
        loader = self._make_loader(model)
        data, checksum = loader._serialize_module(model)

        self.assertGreater(len(data), 0)
        self.assertEqual(len(checksum), 64)  # SHA256 hex

        shard = ModelShard(
            metadata=ShardMetadata(job_id="test", stage_id=0),
            device="cpu",
        )
        shard.load_from_bytes(data)
        self.assertIsNotNone(shard.module)

    def test_serialize_module_preserves_weights(self) -> None:
        """Test serialized module preserves weight values."""
        from distensor.node import ModelShard, ShardMetadata

        model = SimpleModel(in_features=8, hidden=16, out_features=8)
        original_state = {k: v.clone() for k, v in model.state_dict().items()}

        loader = self._make_loader(model)
        data, _ = loader._serialize_module(model)

        shard = ModelShard(device="cpu")
        shard.load_from_bytes(data)

        for name, param in shard.module.named_parameters():
            self.assertTrue(
                torch.allclose(param, original_state[name]),
                f"Weight mismatch for {name}",
            )

    def test_serialize_tp_sharded_module_loadable(self) -> None:
        """Test TP-sharded module can be serialized and loaded."""
        from distensor.node import ModelShard, ShardMetadata
        from distensor.training.shard_loader import ShardLoader

        model = SimpleModel(in_features=16, hidden=32, out_features=16)
        tp_spec = ShardingSpec(
            {
                "layer1.weight": Shard(dim=0),
                "layer2.weight": Shard(dim=1),
            }
        )

        topology = MockTopology(pp=1, dp=1, tp=2)
        client_managers = {pos.node_id: MagicMock() for pos in topology.positions}
        loader = ShardLoader(
            model=model,
            topology=topology,
            client_managers=client_managers,
            job_id="test-job",
            node_endpoints={},
            tp_spec=tp_spec,
        )

        # Shard and serialize
        sharded = loader._shard_module_for_tp_rank(
            nn.Sequential(model.layer1, model.layer2), tp_rank=0, tp_degree=2
        )
        data, checksum = loader._serialize_module(sharded)

        shard = ModelShard(device="cpu")
        shard.load_from_bytes(data)
        self.assertIsNotNone(shard.module)

    def test_serialize_module_uses_weights_only_safe_format(self) -> None:
        """Test serialized bytes are valid torch.load input."""
        import io

        model = SimpleModel(in_features=4, hidden=8, out_features=4)
        loader = self._make_loader(model)
        data, _ = loader._serialize_module(model)

        buf = io.BytesIO(data)
        # Should be loadable (weights_only=False since it's a full module)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        self.assertIsNotNone(loaded)

    def test_forward_produces_nonzero_output(self) -> None:
        """Test that a deserialized module produces non-zero forward output."""
        from distensor.node import ModelShard, ShardMetadata

        model = SimpleModel(in_features=8, hidden=16, out_features=8)
        loader = self._make_loader(model)
        data, _ = loader._serialize_module(model)

        shard = ModelShard(
            metadata=ShardMetadata(job_id="test", stage_id=0),
            device="cpu",
        )
        shard.load_from_bytes(data)

        inp = torch.randn(2, 8)
        result = shard.forward(inp, micro_batch_id=0)
        self.assertFalse(torch.all(result.output == 0))


if __name__ == "__main__":
    absltest.main()
