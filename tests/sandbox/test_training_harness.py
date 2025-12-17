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
from distensor.results import Attribution, LossResult, Timing
from sandbox.data_harness import (
    DataHarness,
    InMemoryDataSource,
    TestDataConfig,
    create_test_batches,
)
from sandbox.training_harness import (
    TrainingHarness,
    TrainingHarnessConfig,
    TrainStepResult,
    create_simple_model,
    create_test_data,
)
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


class DataModuleIntegrationTest(absltest.TestCase):
    """Tests for data module integration with training harness."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        torch.manual_seed(42)

    def _create_dist_model(self, dp: int = 1, pp: int = 1) -> DistributedModel:
        """Create a distributed model."""
        model = create_simple_model(hidden_size=64, vocab_size=100)
        config = ParallelConfig(data_parallel=dp, pipeline_parallel=pp)
        if pp == 1:
            mapping = StageMapping.from_dict({0: ["0", "1", "2", "3"]})
        else:
            mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2", "3"]})
        return DistributedModel(model, config, mapping)

    def test_in_memory_data_source(self) -> None:
        """Test InMemoryDataSource works for training."""
        source = InMemoryDataSource(num_samples=20, seq_len=16, vocab_size=100, seed=42)

        # Verify source yields correct samples
        samples = list(source)
        self.assertEqual(len(samples), 20)
        self.assertIn("input_ids", samples[0])
        self.assertIn("labels", samples[0])
        self.assertEqual(samples[0]["input_ids"].shape, torch.Size([16]))

    def test_create_test_batches_function(self) -> None:
        """Test create_test_batches helper function."""
        batches = create_test_batches(num_batches=5, batch_size=8, seq_len=16, vocab_size=100)

        self.assertEqual(len(batches), 5)
        self.assertIn("input_ids", batches[0])
        self.assertIn("labels", batches[0])
        self.assertEqual(batches[0]["input_ids"].shape, torch.Size([8, 16]))

    def test_train_epoch_with_dict_batches(self) -> None:
        """Test train_epoch accepts dict batches from data module."""
        torch.manual_seed(42)

        dist_model = self._create_dist_model(dp=2, pp=1)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Use dict-format batches (new format from data module) - fixed batch
        batch = create_test_batches(num_batches=1, batch_size=16, seq_len=16, vocab_size=100)[0]

        losses = []
        for _ in range(20):  # More iterations for reliable convergence
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch["input_ids"], batch["labels"])
            losses.append(result.loss)
            optimizer.step()

        # Verify loss decreases (compare averages to reduce noise)
        avg_first = sum(losses[:5]) / 5
        avg_last = sum(losses[-5:]) / 5
        self.assertLess(avg_last, avg_first, "Loss should decrease during training")

    def test_data_harness_generates_files(self) -> None:
        """Test DataHarness generates data files correctly."""
        config = TestDataConfig(num_samples=20, num_files=2, file_format="pt")

        with DataHarness(config) as harness:
            data_dir = harness.generate_test_data()
            self.assertTrue(data_dir.exists())

            # Verify files were created
            files = list(data_dir.glob("*.pt"))
            self.assertEqual(len(files), 2)

    def test_data_harness_creates_source(self) -> None:
        """Test DataHarness creates FileSource from generated data."""
        config = TestDataConfig(num_samples=20, num_files=2, file_format="pt")

        with DataHarness(config) as harness:
            harness.generate_test_data()
            source = harness.create_source()

            # Verify source yields samples
            samples = list(source)
            self.assertEqual(len(samples), 20)

    def test_legacy_tuple_format_still_works(self) -> None:
        """Test that legacy (batch, labels) tuple format still works."""
        torch.manual_seed(42)

        dist_model = self._create_dist_model(dp=2, pp=1)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        # Use legacy tuple format with fixed batch for consistent training
        batch = torch.randint(0, 100, (16, 16))
        labels = torch.randint(0, 100, (16, 16))

        losses = []
        for _ in range(20):  # More iterations for reliable convergence
            optimizer.zero_grad()
            result = dist_model.forward_backward(batch, labels)
            losses.append(result.loss)
            optimizer.step()

        # Verify loss decreases (compare averages to reduce noise)
        avg_first = sum(losses[:5]) / 5
        avg_last = sum(losses[-5:]) / 5
        self.assertLess(avg_last, avg_first, "Loss should decrease during training")


class TrainingHarnessSimulatedTest(absltest.TestCase):
    """Tests using TrainingHarness with simulated topology (no real Docker)."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        torch.manual_seed(42)

    def _create_dist_model(self, dp: int = 2, tp: int = 1, pp: int = 2) -> DistributedModel:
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
        cls.harness = TrainingHarness(TrainingHarnessConfig(default_workers=8))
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

    def test_train_epoch_with_dict_batches(self) -> None:
        """Test training with dict-format batches from data module."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        # Use new dict-format batches
        batches = create_test_batches(num_batches=5, batch_size=8, seq_len=16, vocab_size=100)

        results = self.harness.train_epoch(dist_model, optimizer, batches)

        self.assertEqual(len(results), 5)
        for i, r in enumerate(results):
            self.assertEqual(r.step, i + 1)
            self.assertGreater(r.loss, 0)

    def test_train_with_data_harness(self) -> None:
        """Test full data pipeline: generate -> load -> train."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        # Use DataHarness to generate and load data
        data_config = TestDataConfig(
            num_samples=40,  # Small dataset for testing
            sequence_length=16,
            vocab_size=100,
            num_files=2,
            file_format="pt",
        )

        with DataHarness(data_config) as data_harness:
            # Generate test data files
            data_dir = data_harness.generate_test_data()
            self.assertTrue(data_dir.exists())

            # Create source and iterate
            source = data_harness.create_source()
            samples = list(source)

            # Convert samples to batches (simple batching for test)
            batch_size = 8
            batches = []
            for i in range(0, len(samples), batch_size):
                batch_samples = samples[i : i + batch_size]
                if len(batch_samples) == batch_size:
                    batch = {
                        "input_ids": torch.stack([s["input_ids"] for s in batch_samples]),
                        "labels": torch.stack([s["labels"] for s in batch_samples]),
                    }
                    batches.append(batch)

            # Train with the batches
            results = self.harness.train_epoch(dist_model, optimizer, batches)

            self.assertGreater(len(results), 0)
            for r in results:
                self.assertGreater(r.loss, 0)

    def test_in_memory_source_with_harness(self) -> None:
        """Test InMemoryDataSource with training harness."""
        self.harness.setup_4d_topology(dp=2, tp=2, pp=2)

        dist_model = self._create_dist_model(dp=2, pp=2)
        base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, dist_model)

        self.harness.load_model(dist_model)

        # Use InMemoryDataSource
        source = InMemoryDataSource(num_samples=40, seq_len=16, vocab_size=100, seed=42)

        # Batch the samples
        samples = list(source)
        batch_size = 8
        batches = []
        for i in range(0, len(samples), batch_size):
            batch_samples = samples[i : i + batch_size]
            if len(batch_samples) == batch_size:
                batch = {
                    "input_ids": torch.stack([s["input_ids"] for s in batch_samples]),
                    "labels": torch.stack([s["labels"] for s in batch_samples]),
                }
                batches.append(batch)

        # Train
        results = self.harness.train_epoch(dist_model, optimizer, batches)

        self.assertEqual(len(results), 5)  # 40 samples / 8 batch_size = 5 batches


class TrainStepResultToLossResultTest(absltest.TestCase):
    """Tests for TrainStepResult.to_loss_result() integration."""

    def test_to_loss_result_basic(self) -> None:
        """Test basic conversion to LossResult."""
        result = TrainStepResult(
            loss=0.5,
            grad_norm=1.2,
            forward_ms=50.0,
            backward_ms=40.0,
            sync_ms=10.0,
            step_ms=5.0,
            step=42,
            used_workers=["w0", "w1"],
        )
        loss_result = result.to_loss_result()

        self.assertIsInstance(loss_result, LossResult)
        self.assertEqual(loss_result.loss, 0.5)
        self.assertEqual(loss_result.gradient_norm, 1.2)
        self.assertEqual(loss_result.step, 42)
        self.assertTrue(loss_result.is_valid())

    def test_to_loss_result_with_timing(self) -> None:
        """Test that timing is properly converted."""
        result = TrainStepResult(
            loss=0.5,
            grad_norm=1.0,
            forward_ms=50.0,
            backward_ms=40.0,
            sync_ms=10.0,
            step_ms=5.0,
            step=1,
        )
        loss_result = result.to_loss_result()
        timing = loss_result.timing

        self.assertIsInstance(timing, Timing)
        self.assertEqual(timing.forward_ms, 50.0)
        self.assertEqual(timing.backward_ms, 40.0)
        self.assertEqual(timing.communication_ms, 10.0)
        self.assertAlmostEqual(timing.total_ms, 105.0)

    def test_to_loss_result_with_attribution(self) -> None:
        """Test that attribution is properly converted."""
        result = TrainStepResult(
            loss=0.5,
            grad_norm=1.0,
            step=1,
            workers_by_stage={0: ["w0", "w1"], 1: ["w2", "w3"]},
            stage_forward_times={0: 25.0, 1: 30.0},
            stage_backward_times={0: 20.0, 1: 25.0},
        )
        loss_result = result.to_loss_result()
        attr = loss_result.attribution

        self.assertIsInstance(attr, Attribution)
        self.assertEqual(attr.workers_by_stage[0], ("w0", "w1"))
        self.assertEqual(attr.workers_by_stage[1], ("w2", "w3"))
        self.assertEqual(attr.stage_forward_times_ms[0], 25.0)
        self.assertEqual(attr.stage_backward_times_ms[1], 25.0)

        # Test attribution analysis methods
        all_workers = attr.get_all_workers()
        self.assertEqual(all_workers, {"w0", "w1", "w2", "w3"})

        bottleneck = attr.get_bottleneck_stage()
        self.assertEqual(bottleneck, 1)  # Stage 1 has higher total time (55 vs 45)

    def test_to_loss_result_with_micro_batch_losses(self) -> None:
        """Test that micro-batch losses are preserved."""
        result = TrainStepResult(
            loss=0.5,
            grad_norm=1.0,
            step=1,
            micro_batch_losses=[0.4, 0.5, 0.6],
        )
        loss_result = result.to_loss_result()

        self.assertEqual(loss_result.micro_batch_losses, (0.4, 0.5, 0.6))

    def test_to_loss_result_is_valid_check(self) -> None:
        """Test that TrainStepResult.is_valid works correctly."""
        valid_result = TrainStepResult(loss=0.5, grad_norm=1.0)
        self.assertTrue(valid_result.is_valid())

        nan_loss = TrainStepResult(loss=float("nan"), grad_norm=1.0)
        self.assertFalse(nan_loss.is_valid())

        inf_grad = TrainStepResult(loss=0.5, grad_norm=float("inf"))
        self.assertFalse(inf_grad.is_valid())

    def test_to_loss_result_raise_if_bad(self) -> None:
        """Test that LossResult.raise_if_bad works after conversion."""
        valid_result = TrainStepResult(loss=0.5, grad_norm=1.0, step=1)
        loss_result = valid_result.to_loss_result()
        # Should not raise
        loss_result.raise_if_bad()

        nan_result = TrainStepResult(loss=float("nan"), grad_norm=1.0, step=2)
        nan_loss_result = nan_result.to_loss_result()
        from distensor.core.exceptions import TrainingError

        with self.assertRaises(TrainingError):
            nan_loss_result.raise_if_bad()


if __name__ == "__main__":
    absltest.main()
