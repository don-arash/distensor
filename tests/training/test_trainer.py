"""Tests for Trainer class."""

from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.nn import DistributedModel, StageMapping
from distensor.optim import DistributedOptimizer
from distensor.training.trainer import StepResult, Trainer, TrainingResult


class TestStepResult(absltest.TestCase):
    """Tests for StepResult dataclass."""

    def test_default_values(self):
        """Test default result values."""
        result = StepResult(loss=0.5)

        self.assertEqual(result.loss, 0.5)
        self.assertEqual(result.grad_norm, 0.0)
        self.assertEqual(result.step, 0)

    def test_is_valid_with_valid_values(self):
        """Test is_valid returns True for valid values."""
        result = StepResult(loss=0.5, grad_norm=1.0)
        self.assertTrue(result.is_valid())

    def test_is_valid_with_nan_loss(self):
        """Test is_valid returns False for NaN loss."""
        result = StepResult(loss=float("nan"))
        self.assertFalse(result.is_valid())

    def test_is_valid_with_inf_loss(self):
        """Test is_valid returns False for infinite loss."""
        result = StepResult(loss=float("inf"))
        self.assertFalse(result.is_valid())

    def test_is_valid_with_nan_grad_norm(self):
        """Test is_valid returns False for NaN grad norm."""
        result = StepResult(loss=0.5, grad_norm=float("nan"))
        self.assertFalse(result.is_valid())


class TestTrainingResult(absltest.TestCase):
    """Tests for TrainingResult dataclass."""

    def test_default_values(self):
        """Test default training result values."""
        result = TrainingResult(final_loss=0.1)

        self.assertEqual(result.final_loss, 0.1)
        self.assertEqual(result.total_steps, 0)
        self.assertEqual(result.total_epochs, 0)
        self.assertEqual(result.best_loss, float("inf"))

    def test_custom_values(self):
        """Test training result with custom values."""
        result = TrainingResult(
            final_loss=0.1,
            total_steps=1000,
            total_epochs=10,
            elapsed_seconds=3600.0,
            loss_history=[0.5, 0.3, 0.1],
            best_loss=0.08,
            best_step=950,
        )

        self.assertEqual(result.final_loss, 0.1)
        self.assertEqual(result.total_steps, 1000)
        self.assertEqual(result.total_epochs, 10)
        self.assertEqual(result.elapsed_seconds, 3600.0)
        self.assertEqual(len(result.loss_history), 3)
        self.assertEqual(result.best_loss, 0.08)
        self.assertEqual(result.best_step, 950)


class TestTrainer(absltest.TestCase):
    """Tests for Trainer class."""

    def _create_model(self):
        """Create a simple model for testing."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5),
        )
        config = ParallelConfig(pipeline_parallel=1)
        mapping = StageMapping.from_dict({0: ["0", "1", "2"]})
        return DistributedModel(model, config, mapping)

    def _create_optimizer(self, model):
        """Create optimizer for testing."""
        base_opt = torch.optim.SGD(model.parameters(), lr=0.01)
        return DistributedOptimizer(base_opt, model=model)

    def test_initialization_requires_topology_or_hub(self):
        """Test that trainer requires either topology or hub_endpoint."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        with self.assertRaises(ConfigurationError):
            Trainer(model=model, optimizer=optimizer)

    def test_initialization_with_hub_endpoint(self):
        """Test trainer initialization with hub endpoint."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        # This should not raise
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

        self.assertEqual(trainer.current_step, 0)
        self.assertEqual(trainer.current_epoch, 0)

    def test_properties(self):
        """Test trainer properties."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

        self.assertEqual(trainer.current_step, 0)
        self.assertEqual(trainer.current_epoch, 0)
        self.assertEqual(trainer.losses, [])
        self.assertEqual(trainer.best_loss, float("inf"))
        self.assertFalse(trainer.is_training)

    def test_reset(self):
        """Test trainer reset."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

        # Simulate some training
        trainer._current_step = 100
        trainer._losses = [0.5, 0.3, 0.1]
        trainer._best_loss = 0.1

        # Reset
        trainer.reset()

        self.assertEqual(trainer.current_step, 0)
        self.assertEqual(trainer.losses, [])
        self.assertEqual(trainer.best_loss, float("inf"))

    def test_train_step_local(self):
        """Test train step with local execution."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

        batch = torch.randn(4, 10)
        labels = torch.randint(0, 5, (4,))

        result = trainer.train_step(batch, labels)

        self.assertIsInstance(result, StepResult)
        self.assertGreater(result.loss, 0)
        self.assertEqual(trainer.current_step, 1)
        self.assertEqual(len(trainer.losses), 1)

    def test_train_step_with_dict_batch(self):
        """Test train step with dict batch input."""
        model = self._create_model()
        optimizer = self._create_optimizer(model)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

        batch = {"input_ids": torch.randn(4, 10)}
        labels = torch.randint(0, 5, (4,))

        result = trainer.train_step(batch, labels)

        self.assertIsInstance(result, StepResult)
        self.assertEqual(trainer.current_step, 1)


class TestTrainerCallbacks(absltest.TestCase):
    """Tests for Trainer callback integration."""

    def _create_trainer(self):
        """Create trainer for testing."""
        model = nn.Sequential(nn.Linear(10, 5))
        config = ParallelConfig(pipeline_parallel=1)
        mapping = StageMapping.from_dict({0: ["0"]})
        dist_model = DistributedModel(model, config, mapping)
        base_opt = torch.optim.SGD(dist_model.parameters(), lr=0.01)
        optimizer = DistributedOptimizer(base_opt, model=dist_model)

        return Trainer(
            model=dist_model,
            optimizer=optimizer,
            hub_endpoint="localhost:50051",
        )

    def test_callback_invocation(self):
        """Test that callbacks are invoked during training."""
        trainer = self._create_trainer()

        # Add mock callback
        callback = MagicMock()
        callback.should_stop.return_value = False
        trainer._callbacks.append(callback)

        # Train one step
        batch = torch.randn(4, 10)
        labels = torch.randint(0, 5, (4,))
        trainer.train_step(batch, labels)

        # Verify callbacks were called
        callback.on_step_begin.assert_called_once()
        callback.on_step_end.assert_called_once()


if __name__ == "__main__":
    absltest.main()

