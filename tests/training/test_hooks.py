"""Tests for training callbacks and hooks."""

from absl.testing import absltest

from distensor.training.hooks import (
    EarlyStoppingCallback,
    LoggingCallback,
    TrainingCallback,
    TrainingState,
)


class MockTrainer:
    """Mock trainer for testing callbacks."""

    pass


class TestTrainingState(absltest.TestCase):
    """Tests for TrainingState dataclass."""

    def test_default_values(self):
        """Test default state values."""
        state = TrainingState()

        self.assertEqual(state.epoch, 0)
        self.assertEqual(state.step, 0)
        self.assertEqual(state.loss, 0.0)
        self.assertEqual(state.grad_norm, 0.0)
        self.assertEqual(state.learning_rate, 0.0)
        self.assertTrue(state.is_training)

    def test_custom_values(self):
        """Test state with custom values."""
        state = TrainingState(
            epoch=5,
            step=100,
            loss=0.5,
            grad_norm=1.2,
            learning_rate=0.001,
            is_training=False,
        )

        self.assertEqual(state.epoch, 5)
        self.assertEqual(state.step, 100)
        self.assertEqual(state.loss, 0.5)
        self.assertEqual(state.grad_norm, 1.2)
        self.assertEqual(state.learning_rate, 0.001)
        self.assertFalse(state.is_training)


class TestTrainingCallback(absltest.TestCase):
    """Tests for base TrainingCallback."""

    def test_default_methods_are_noop(self):
        """Test that default callback methods do nothing."""
        callback = TrainingCallback()
        trainer = MockTrainer()
        state = TrainingState()

        # These should not raise
        callback.on_train_begin(trainer, state)
        callback.on_train_end(trainer, state)
        callback.on_epoch_begin(trainer, state)
        callback.on_epoch_end(trainer, state)
        callback.on_step_begin(trainer, state)
        callback.on_checkpoint_save(trainer, state, "/path")
        callback.on_checkpoint_load(trainer, state, "/path")

    def test_should_stop_returns_false(self):
        """Test that default should_stop returns False."""
        callback = TrainingCallback()
        trainer = MockTrainer()
        state = TrainingState()

        self.assertFalse(callback.should_stop(trainer, state))


class TestLoggingCallback(absltest.TestCase):
    """Tests for LoggingCallback."""

    def test_initialization(self):
        """Test callback initialization."""
        callback = LoggingCallback(log_every_n_steps=20)
        self.assertEqual(callback._log_every, 20)

    def test_epoch_begin_clears_losses(self):
        """Test that epoch begin clears loss history."""
        callback = LoggingCallback()
        callback._epoch_losses = [1.0, 2.0, 3.0]

        trainer = MockTrainer()
        state = TrainingState()
        callback.on_epoch_begin(trainer, state)

        self.assertEqual(callback._epoch_losses, [])


class MockStepResult:
    """Mock step result for testing."""

    def __init__(self, loss: float, grad_norm: float = 0.0):
        self.loss = loss
        self.grad_norm = grad_norm


class TestEarlyStoppingCallback(absltest.TestCase):
    """Tests for EarlyStoppingCallback."""

    def test_initialization(self):
        """Test callback initialization."""
        callback = EarlyStoppingCallback(patience=50, min_delta=0.01)
        self.assertEqual(callback._patience, 50)
        self.assertEqual(callback._min_delta, 0.01)
        self.assertIsNone(callback._best_loss)

    def test_train_begin_resets_state(self):
        """Test that train begin resets state."""
        callback = EarlyStoppingCallback()
        callback._best_loss = 0.5
        callback._steps_without_improvement = 100

        trainer = MockTrainer()
        state = TrainingState()
        callback.on_train_begin(trainer, state)

        self.assertIsNone(callback._best_loss)
        self.assertEqual(callback._steps_without_improvement, 0)

    def test_should_stop_when_no_improvement(self):
        """Test early stopping triggers after patience exceeded."""
        callback = EarlyStoppingCallback(patience=10, check_every_n_steps=1)
        trainer = MockTrainer()

        # Simulate training with no improvement
        callback._best_loss = 0.5
        callback._steps_without_improvement = 15

        state = TrainingState()
        self.assertTrue(callback.should_stop(trainer, state))

    def test_should_not_stop_during_improvement(self):
        """Test no early stopping during improvement."""
        callback = EarlyStoppingCallback(patience=10)
        trainer = MockTrainer()

        callback._steps_without_improvement = 5

        state = TrainingState()
        self.assertFalse(callback.should_stop(trainer, state))


if __name__ == "__main__":
    absltest.main()

