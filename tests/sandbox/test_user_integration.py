"""Unit tests for user-facing integration APIs.

These tests verify the user-facing APIs work correctly for the
"pip install distensor" user experience.

Tests cover:
- ds.init() / ds.reset() lifecycle
- train_step() returns valid StepResult
- Manual training loop completion
- Checkpoint save/load in user loop
- API key validation

Run with:
    SANDBOX_RUNNING=1 make sandbox-test
"""

import os
import tempfile
import unittest
from pathlib import Path

import torch
from absl.testing import absltest

import distensor as ds
from distensor.core.config import ParallelConfig
from distensor.core.exceptions import SessionError
from distensor.data import DataLoader, SyntheticSource
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.training import Trainer
from distensor.training.trainer import StepResult
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec

SKIP_DOCKER = os.environ.get("SKIP_DOCKER_TESTS", "0") == "1"
REQUIRE_RUNNING_SANDBOX = os.environ.get("SANDBOX_RUNNING", "0") == "1"


class SessionLifecycleTest(absltest.TestCase):
    """Test ds.init() / ds.reset() lifecycle."""

    def tearDown(self) -> None:
        if ds.is_initialized():
            ds.reset()

    def test_init_creates_session(self) -> None:
        """ds.init() should create a valid session."""
        self.assertFalse(ds.is_initialized())

        session = ds.init(mode="local")

        self.assertTrue(ds.is_initialized())
        self.assertEqual(session.mode, ds.Mode.LOCAL)

    def test_double_init_raises_error(self) -> None:
        """ds.init() twice without reset() should raise SessionError."""
        ds.init(mode="local")

        with self.assertRaises(SessionError):
            ds.init(mode="local")

    def test_reset_allows_reinit(self) -> None:
        """ds.reset() should allow re-initialization."""
        ds.init(mode="local")
        ds.reset()

        self.assertFalse(ds.is_initialized())

        session = ds.init(mode="local_distributed")
        self.assertEqual(session.mode, ds.Mode.LOCAL_DISTRIBUTED)

    def test_get_session_before_init_raises_error(self) -> None:
        """ds.get_session() before init should raise SessionError."""
        with self.assertRaises(SessionError):
            ds.get_session()

    def test_sandbox_mode_requires_api_key(self) -> None:
        """Sandbox mode should require API key."""
        with self.assertRaises(SessionError):
            ds.init(mode="sandbox")  # No API key

    def test_sandbox_mode_with_api_key(self) -> None:
        """Sandbox mode should work with API key."""
        session = ds.init(mode="sandbox", api_key="dst_test_abc123")
        self.assertEqual(session.mode, ds.Mode.SANDBOX)
        self.assertTrue(session.backend.is_cloud())


class LocalTrainStepTest(absltest.TestCase):
    """Test train_step() in local mode (no workers)."""

    def setUp(self) -> None:
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_train_step_returns_step_result(self) -> None:
        """train_step() should return a StepResult object."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
            micro_batch_size=4,
        )

        inputs = torch.randint(0, 32, (8, 4))
        labels = torch.randint(0, 32, (8, 4))

        result = trainer.train_step(inputs, labels)

        self.assertIsInstance(result, StepResult)
        self.assertIsInstance(result.loss, float)
        self.assertGreater(result.step, 0)

    def test_train_step_loss_is_valid(self) -> None:
        """train_step() should return a valid (non-NaN) loss."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
        )

        inputs = torch.randint(0, 32, (4, 4))
        labels = torch.randint(0, 32, (4, 4))

        result = trainer.train_step(inputs, labels)

        self.assertTrue(result.is_valid())

    def test_multiple_train_steps(self) -> None:
        """Multiple train_step() calls should increment step counter."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
        )

        inputs = torch.randint(0, 32, (4, 4))
        labels = torch.randint(0, 32, (4, 4))

        result1 = trainer.train_step(inputs, labels)
        result2 = trainer.train_step(inputs, labels)
        result3 = trainer.train_step(inputs, labels)

        self.assertEqual(result1.step, 1)
        self.assertEqual(result2.step, 2)
        self.assertEqual(result3.step, 3)

    def _create_local_topology(self):
        """Create a minimal local topology for testing."""
        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        return TopologyAssignment(
            job_id="test-job",
            dp_degree=1,
            tp_degree=1,
            pp_degree=1,
            sp_degree=1,
            positions=[
                NodePosition(
                    node_id="local-0",
                    dp_rank=0,
                    tp_rank=0,
                    pp_stage=0,
                    sp_rank=0,
                )
            ],
        )


class ManualTrainingLoopTest(absltest.TestCase):
    """Test manual training loop patterns."""

    def setUp(self) -> None:
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_manual_loop_with_dataloader(self) -> None:
        """Manual training loop with DataLoader should complete."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
        )

        source = SyntheticSource(total_samples=16, seq_len=4, vocab_size=32, seed=42)
        loader = DataLoader(
            source=source,
            global_batch_size=4,
            micro_batch_size=2,
            dp_degree=1,
            shuffle=False,
        )

        losses = []
        for batch in loader:
            inputs = batch.get("input_ids", batch.get("inputs"))
            labels = batch.get("labels", batch.get("targets"))
            result = trainer.train_step(inputs, labels)
            losses.append(result.loss)

        self.assertGreater(len(losses), 0)
        self.assertTrue(all(loss == loss for loss in losses))  # No NaN

    def test_manual_loop_with_dict_batch(self) -> None:
        """train_step() should handle dict batch format."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
        )

        batch = {
            "input_ids": torch.randint(0, 32, (4, 4)),
            "labels": torch.randint(0, 32, (4, 4)),
        }

        result = trainer.train_step(batch, batch["labels"])
        self.assertIsInstance(result, StepResult)

    def _create_local_topology(self):
        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        return TopologyAssignment(
            job_id="test-job",
            dp_degree=1,
            tp_degree=1,
            pp_degree=1,
            sp_degree=1,
            positions=[
                NodePosition(node_id="local-0", dp_rank=0, tp_rank=0, pp_stage=0, sp_rank=0)
            ],
        )


class CheckpointInLoopTest(absltest.TestCase):
    """Test checkpointing within manual training loop."""

    def setUp(self) -> None:
        ds.init(mode="local")
        self._temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        ds.reset()
        import shutil

        shutil.rmtree(self._temp_dir, ignore_errors=True)

    def test_save_checkpoint_in_loop(self) -> None:
        """Checkpoint save during training should succeed."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        dist_model = DistributedModel(model, config, stage_mapping)

        optimizer = torch.optim.AdamW(dist_model.parameters(), lr=1e-3)
        dist_optimizer = DistributedOptimizer(optimizer, dist_model)

        trainer = Trainer(
            model=dist_model,
            optimizer=dist_optimizer,
            topology=self._create_local_topology(),
        )

        # Train a few steps
        inputs = torch.randint(0, 32, (4, 4))
        labels = torch.randint(0, 32, (4, 4))

        for _ in range(3):
            trainer.train_step(inputs, labels)

        # Save checkpoint
        ckpt_path = Path(self._temp_dir) / "checkpoint"
        manifest = trainer.save_checkpoint(str(ckpt_path))

        self.assertIsNotNone(manifest)
        self.assertTrue(ckpt_path.exists())

    def test_load_checkpoint_and_resume(self) -> None:
        """Checkpoint load and resume should restore training state."""
        # First training run
        model1 = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1)
        stage_mapping = build_stage_mapping(model1, pp_degree=1)
        dist_model1 = DistributedModel(model1, config, stage_mapping)

        optimizer1 = torch.optim.AdamW(dist_model1.parameters(), lr=1e-3)
        dist_optimizer1 = DistributedOptimizer(optimizer1, dist_model1)

        trainer1 = Trainer(
            model=dist_model1,
            optimizer=dist_optimizer1,
            topology=self._create_local_topology(),
        )

        inputs = torch.randint(0, 32, (4, 4))
        labels = torch.randint(0, 32, (4, 4))

        for _ in range(5):
            trainer1.train_step(inputs, labels)

        ckpt_path = Path(self._temp_dir) / "checkpoint"
        trainer1.save_checkpoint(str(ckpt_path))

        saved_step = trainer1.current_step

        # Second training run - resume from checkpoint
        model2 = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        dist_model2 = DistributedModel(model2, config, stage_mapping)

        optimizer2 = torch.optim.AdamW(dist_model2.parameters(), lr=1e-3)
        dist_optimizer2 = DistributedOptimizer(optimizer2, dist_model2)

        trainer2 = Trainer(
            model=dist_model2,
            optimizer=dist_optimizer2,
            topology=self._create_local_topology(),
        )

        trainer2.load_checkpoint(str(ckpt_path))

        self.assertEqual(trainer2.current_step, saved_step)

    def _create_local_topology(self):
        from distensor.hub.registry.topology import NodePosition, TopologyAssignment

        return TopologyAssignment(
            job_id="test-job",
            dp_degree=1,
            tp_degree=1,
            pp_degree=1,
            sp_degree=1,
            positions=[
                NodePosition(node_id="local-0", dp_rank=0, tp_rank=0, pp_stage=0, sp_rank=0)
            ],
        )


class ModelWrappingTest(absltest.TestCase):
    """Test DistributedModel wrapping patterns."""

    def setUp(self) -> None:
        ds.init(mode="local")

    def tearDown(self) -> None:
        ds.reset()

    def test_wrap_model_dp_only(self) -> None:
        """Wrapping model for DP-only should work."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)

        dist_model = DistributedModel(model, config, stage_mapping)

        self.assertEqual(dist_model.parallel_config.data_parallel, 2)
        self.assertEqual(dist_model.parallel_config.total_workers, 2)

    def test_wrap_model_tp_only(self) -> None:
        """Wrapping model for TP-only should work."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=1)
        config = ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1)
        stage_mapping = build_stage_mapping(model, pp_degree=1)
        tp_spec = build_tp_spec(model, tp_degree=2)

        dist_model = DistributedModel(model, config, stage_mapping, tensor_parallel_spec=tp_spec)

        self.assertEqual(dist_model.parallel_config.tensor_parallel, 2)
        self.assertIsNotNone(dist_model._tensor_parallel_spec)

    def test_wrap_model_3d_parallel(self) -> None:
        """Wrapping model for 3D parallelism should work."""
        model = ToyTransformer(vocab_size=32, hidden_size=16, num_layers=4)
        config = ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)
        stage_mapping = build_stage_mapping(model, pp_degree=2)
        tp_spec = build_tp_spec(model, tp_degree=2)

        dist_model = DistributedModel(model, config, stage_mapping, tensor_parallel_spec=tp_spec)

        self.assertEqual(dist_model.parallel_config.total_workers, 8)


@unittest.skipIf(SKIP_DOCKER, "Docker tests disabled")
@unittest.skipUnless(REQUIRE_RUNNING_SANDBOX, "Requires running sandbox (set SANDBOX_RUNNING=1)")
class SandboxUserLoopTest(absltest.TestCase):
    """Integration tests for user training loops against sandbox."""

    def setUp(self) -> None:
        ds.reset() if ds.is_initialized() else None
        ds.init(mode="sandbox", api_key="dst_test_sandbox_key")

    def tearDown(self) -> None:
        ds.reset()

    def test_user_loop_dp_scenario(self) -> None:
        """user_loop_dp scenario should complete successfully."""
        from sandbox.scenarios import user_loop_dp

        # Run the high-level demo only (faster)
        user_loop_dp.run_high_level(
            hub_endpoint="localhost:50051",
            checkpoint_dir="/tmp/test_checkpoints",
        )

    def test_user_loop_tp_scenario(self) -> None:
        """user_loop_tp scenario should complete successfully."""
        from sandbox.scenarios import user_loop_tp

        user_loop_tp.run_high_level(
            hub_endpoint="localhost:50051",
            checkpoint_dir="/tmp/test_checkpoints",
        )


if __name__ == "__main__":
    absltest.main()
