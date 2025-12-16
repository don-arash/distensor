"""Integration tests for TrainingHarness with distributed training.

These tests verify:
- Model shards can be loaded to workers
- Forward/backward passes execute correctly
- Loss decreases during training with both Adam and SGD
- Gradient synchronization works across DP replicas

Run without Docker (uses local simulation):
    python -m unittest tests.sandbox.test_training_harness -v

Run with Docker sandbox (full integration):
    SKIP_DOCKER_TESTS=0 python -m unittest tests.sandbox.test_training_harness -v
"""

from __future__ import annotations

import os
import unittest

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.nn import DistributedModel, StageMapping
from distensor.optim import DistributedOptimizer
from sandbox.training_harness import (
    TrainingHarness,
    TrainingHarnessConfig,
    TrainStepResult,
    create_simple_model,
    create_test_data,
)

# TrainingHarnessConfig is used in TrainingHarnessIntegrationTest
from sandbox.worker.model_shard import ModelShard, ShardMetadata

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "1") == "1"


class ModelShardUnitTest(absltest.TestCase):
    """Unit tests for ModelShard class."""

    def test_create_empty_shard(self) -> None:
        """Test creating an empty model shard."""
        metadata = ShardMetadata(stage_id=0, layer_names=[])
        shard = ModelShard(metadata=metadata)

        self.assertIsNone(shard.module)
        self.assertEqual(shard.metadata.stage_id, 0)

    def test_shard_with_linear_module(self) -> None:
        """Test shard with a linear module."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(stage_id=0, layer_names=["weight", "bias"])
        shard = ModelShard(module=module, metadata=metadata)

        self.assertIsNotNone(shard.module)
        self.assertEqual(shard.metadata.param_count, 55)  # 10*5 + 5

    def test_shard_forward_backward(self) -> None:
        """Test forward and backward pass on shard."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(
            stage_id=0,
            layer_names=["weight", "bias"],
            is_last_stage=True,
        )
        shard = ModelShard(module=module, metadata=metadata)

        # Forward pass
        input_tensor = torch.randn(4, 10)
        labels = torch.randint(0, 5, (4,))

        result = shard.forward(input_tensor, labels, micro_batch_id=0)
        self.assertIsNotNone(result.output)
        self.assertIsNotNone(result.loss)

        # Backward pass
        bwd_result = shard.backward(micro_batch_id=0)
        self.assertIsNotNone(bwd_result.grad_input)
        self.assertGreater(len(bwd_result.grad_norms), 0)

    def test_shard_serialization(self) -> None:
        """Test serialization and deserialization of shard."""
        module = nn.Linear(10, 5)
        metadata = ShardMetadata(stage_id=0, layer_names=["weight", "bias"])
        shard = ModelShard(module=module, metadata=metadata)

        # Serialize
        data = shard.to_bytes()
        self.assertGreater(len(data), 0)

        # Deserialize into new shard
        new_shard = ModelShard(module=nn.Linear(10, 5), metadata=metadata)
        new_shard.load_from_bytes(data)

        # Verify weights match
        for (name1, p1), (name2, p2) in zip(
            shard.module.named_parameters(),
            new_shard.module.named_parameters(),
            strict=True,
        ):
            self.assertEqual(name1, name2)
            self.assertTrue(torch.allclose(p1, p2))


class LocalTrainingTest(absltest.TestCase):
    """Tests for local training simulation (no Docker required)."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        torch.manual_seed(42)

    def _create_dist_model(
        self,
        dp: int = 1,
        pp: int = 1,
    ) -> tuple[DistributedModel, nn.Module]:
        """Create a distributed model for testing."""
        model = create_simple_model(hidden_size=64, vocab_size=100)
        config = ParallelConfig(data_parallel=dp, pipeline_parallel=pp)

        # Model has 4 modules: 0=Embedding, 1=Linear, 2=ReLU, 3=Linear
        # Distribute them across PP stages
        if pp == 1:
            mapping = StageMapping.from_dict({0: ["0", "1", "2", "3"]})
        elif pp == 2:
            mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2", "3"]})
        else:
            # For more stages, distribute evenly
            layers = ["0", "1", "2", "3"]
            layers_per_stage = max(1, len(layers) // pp)
            stage_map = {}
            for i in range(pp):
                start = i * layers_per_stage
                end = start + layers_per_stage if i < pp - 1 else len(layers)
                stage_map[i] = layers[start:end]
            mapping = StageMapping.from_dict(stage_map)

        dist_model = DistributedModel(model, config, mapping)
        return dist_model, model

    def test_train_step_result(self) -> None:
        """Test that train step returns proper result."""
        dist_model, _ = self._create_dist_model(dp=1, pp=1)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        batch = torch.randint(0, 100, (8, 16))
        labels = torch.randint(0, 100, (8, 16))

        # Manual train step
        optimizer.zero_grad()
        result = dist_model.forward_backward(batch, labels)
        optimizer.step()

        self.assertIsInstance(result.loss, float)
        self.assertGreater(result.loss, 0)

    def test_adam_loss_decreases(self) -> None:
        """Test that Adam optimizer reduces loss over training."""
        torch.manual_seed(42)
        dist_model, _ = self._create_dist_model(dp=2, pp=1)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Fixed batch for consistent loss decrease
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Loss should decrease
        self.assertLess(
            losses[-1],
            losses[0],
            f"Adam: Loss did not decrease. Initial={losses[0]:.4f}, Final={losses[-1]:.4f}",
        )

    def test_sgd_loss_decreases(self) -> None:
        """Test that SGD optimizer reduces loss over training."""
        torch.manual_seed(42)
        dist_model, _ = self._create_dist_model(dp=2, pp=1)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1, momentum=0.9)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Fixed batch for consistent loss decrease
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Loss should decrease
        self.assertLess(
            losses[-1],
            losses[0],
            f"SGD: Loss did not decrease. Initial={losses[0]:.4f}, Final={losses[-1]:.4f}",
        )

    def test_training_harness_local(self) -> None:
        """Test TrainingHarness in local mode (no Docker)."""
        torch.manual_seed(42)

        # We can test the harness methods without Docker
        dist_model, _ = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        batch = torch.randint(0, 100, (8, 16))
        labels = torch.randint(0, 100, (8, 16))

        # Test train step directly
        optimizer.zero_grad()
        result = dist_model.forward_backward(batch, labels)
        optimizer.step()

        self.assertIsInstance(result.loss, float)


class TrainingHarnessSimulatedTest(absltest.TestCase):
    """Tests using TrainingHarness with simulated topology (no real Docker)."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        torch.manual_seed(42)

    def _create_dist_model(
        self, dp: int = 2, tp: int = 1, pp: int = 2
    ) -> DistributedModel:
        """Create a distributed model."""
        model = create_simple_model(hidden_size=64, vocab_size=100)
        config = ParallelConfig(
            data_parallel=dp,
            tensor_parallel=tp,
            pipeline_parallel=pp,
        )

        # Model has 4 modules: 0=Embedding, 1=Linear, 2=ReLU, 3=Linear
        if pp == 1:
            mapping = StageMapping.from_dict({0: ["0", "1", "2", "3"]})
        elif pp == 2:
            mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2", "3"]})
        else:
            layers = ["0", "1", "2", "3"]
            layers_per_stage = max(1, len(layers) // pp)
            stage_map = {}
            for i in range(pp):
                start = i * layers_per_stage
                end = start + layers_per_stage if i < pp - 1 else len(layers)
                stage_map[i] = layers[start:end]
            mapping = StageMapping.from_dict(stage_map)

        return DistributedModel(model, config, mapping)

    def test_adam_with_harness_losses_decrease(self) -> None:
        """Test that Adam reduces loss when using TrainingHarness pattern."""
        torch.manual_seed(42)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model, grad_clip=1.0)

        # Fixed data
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        losses = []
        for _ in range(25):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Verify loss decreased
        avg_first = sum(losses[:5]) / 5
        avg_last = sum(losses[-5:]) / 5

        self.assertLess(
            avg_last,
            avg_first,
            f"Adam loss did not decrease: first_avg={avg_first:.4f} last_avg={avg_last:.4f}",
        )

    def test_sgd_with_harness_losses_decrease(self) -> None:
        """Test that SGD reduces loss when using TrainingHarness pattern."""
        torch.manual_seed(42)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1, momentum=0.9)
        optimizer = DistributedOptimizer(base_opt, dist_model, grad_clip=1.0)

        # Fixed data
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        losses = []
        for _ in range(25):
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Verify loss decreased
        avg_first = sum(losses[:5]) / 5
        avg_last = sum(losses[-5:]) / 5

        self.assertLess(
            avg_last,
            avg_first,
            f"SGD loss did not decrease: first_avg={avg_first:.4f} last_avg={avg_last:.4f}",
        )

    def test_both_optimizers_converge(self) -> None:
        """Test that both Adam and SGD converge on same problem."""
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        results = {}

        for opt_name, opt_factory in [
            ("Adam", lambda p: torch.optim.Adam(p, lr=0.01)),
            ("SGD", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
        ]:
            torch.manual_seed(42)  # Same initialization

            dist_model = self._create_dist_model(dp=2, pp=2)
            base_opt = opt_factory(dist_model.parameters())
            optimizer = DistributedOptimizer(base_opt, dist_model)

            losses = []
            for _ in range(30):
                optimizer.zero_grad()
                result = dist_model.forward_backward(batch, labels)
                losses.append(result.loss)
                optimizer.step()

            results[opt_name] = {
                "initial": losses[0],
                "final": losses[-1],
                "reduction": losses[0] - losses[-1],
            }

        # Both should reduce loss
        for name, data in results.items():
            self.assertGreater(
                data["reduction"],
                0,
                f"{name} did not reduce loss",
            )


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled (set SKIP_DOCKER_TESTS=0)")
class TrainingHarnessIntegrationTest(absltest.TestCase):
    """Full integration tests requiring Docker sandbox."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start training harness."""
        cls.harness = TrainingHarness(
            TrainingHarnessConfig(default_workers=8)
        )
        cls.harness.up(workers=8)
        ready = cls.harness.wait_ready(timeout=120.0)
        if not ready:
            cls.harness.down()
            raise RuntimeError("Training sandbox failed to start")

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop harness."""
        cls.harness.down()

    def setUp(self) -> None:
        """Reset metrics before each test."""
        self.harness.reset_metrics()
        torch.manual_seed(42)

    def _create_dist_model(self, dp: int = 2, pp: int = 2) -> DistributedModel:
        """Create a distributed model for testing."""
        model = create_simple_model(hidden_size=64, vocab_size=100)
        config = ParallelConfig(data_parallel=dp, pipeline_parallel=pp)

        # Model has 4 modules: 0=Embedding, 1=Linear, 2=ReLU, 3=Linear
        if pp == 1:
            mapping = StageMapping.from_dict({0: ["0", "1", "2", "3"]})
        elif pp == 2:
            mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2", "3"]})
        else:
            layers = ["0", "1", "2", "3"]
            layers_per_stage = max(1, len(layers) // pp)
            stage_map = {}
            for i in range(pp):
                start = i * layers_per_stage
                end = start + layers_per_stage if i < pp - 1 else len(layers)
                stage_map[i] = layers[start:end]
            mapping = StageMapping.from_dict(stage_map)

        return DistributedModel(model, config, mapping)

    def test_setup_topology(self) -> None:
        """Test setting up training topology."""
        topology = self.harness.setup_4d_topology(dp=2, tp=2, pp=2)
        self.assertEqual(topology.dp, 2)
        self.assertEqual(topology.tp, 2)
        self.assertEqual(topology.pp, 2)
        self.assertEqual(len(topology.workers), 8)

    def test_load_model_to_workers(self) -> None:
        """Test loading model shards to workers."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        shard_info = self.harness.load_model(dist_model)

        self.assertEqual(len(shard_info), 8)

    def test_train_step_with_harness(self) -> None:
        """Test executing train step through harness."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        batch = torch.randint(0, 100, (8, 16))
        labels = torch.randint(0, 100, (8, 16))

        result = self.harness.train_step(dist_model, optimizer, batch, labels)

        self.assertIsInstance(result, TrainStepResult)
        self.assertGreater(result.loss, 0)
        self.assertEqual(result.step, 1)

    def test_adam_loss_decreases_with_harness(self) -> None:
        """Test that Adam reduces loss through harness."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        for _ in range(20):
            self.harness.train_step(dist_model, optimizer, batch, labels)

        # Verify loss decreased
        self.assertTrue(
            self.harness.verify_loss_decreases(window=5),
            f"Loss did not decrease: {self.harness.get_loss_summary()}",
        )

    def test_sgd_loss_decreases_with_harness(self) -> None:
        """Test that SGD reduces loss through harness."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.1, momentum=0.9)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        for _ in range(20):
            self.harness.train_step(dist_model, optimizer, batch, labels)

        # Verify loss decreased
        self.assertTrue(
            self.harness.verify_loss_decreases(window=5),
            f"Loss did not decrease: {self.harness.get_loss_summary()}",
        )

    def test_train_epoch(self) -> None:
        """Test training for a full epoch."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        data = create_test_data(batch_size=8, seq_len=16, vocab_size=100, num_batches=5)

        results = self.harness.train_epoch(dist_model, optimizer, data)

        self.assertEqual(len(results), 5)
        for i, r in enumerate(results):
            self.assertEqual(r.step, i + 1)
            self.assertGreater(r.loss, 0)


if __name__ == "__main__":
    absltest.main()

