"""Training callbacks and hooks.

Provides extension points for training events like step completion,
epoch boundaries, and checkpointing.
"""

from __future__ import annotations

import logging
from abc import ABC
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.training.trainer import StepResult, Trainer

logger = logging.getLogger(__name__)


@dataclass
class TrainingState:
    """Current training state passed to callbacks.

    Attributes:
        epoch: Current epoch number (0-indexed).
        step: Global step number.
        loss: Current loss value.
        grad_norm: Current gradient norm.
        learning_rate: Current learning rate.
        is_training: Whether model is in training mode.

    Example:
        >>> from distensor.training.hooks import TrainingState
        >>> state = TrainingState(epoch=1, step=10, loss=0.5)
        >>> state.step
        10
    """

    epoch: int = 0
    step: int = 0
    loss: float = 0.0
    grad_norm: float = 0.0
    learning_rate: float = 0.0
    is_training: bool = True


class TrainingCallback(ABC):  # noqa: B024
    """Base class for training callbacks.

    Subclass this to hook into training events. All methods are optional
    and have default no-op implementations.

    Example:
        >>> class MyCallback(TrainingCallback):
        ...     def on_step_end(self, trainer, state, result):
        ...         print(f"Step {state.step}: loss={result.loss:.4f}")
    """

    def on_train_begin(self, trainer: Trainer, state: TrainingState) -> None:  # noqa: B027
        """Called at the start of training.

        Example:
            >>> from distensor.training.hooks import TrainingCallback
            >>> callback = TrainingCallback()
            >>> isinstance(callback, TrainingCallback)
            True
        """
        pass

    def on_train_end(self, trainer: Trainer, state: TrainingState) -> None:  # noqa: B027
        """Called at the end of training.

        Example:
            >>> from distensor.training.hooks import TrainingCallback
            >>> callback = TrainingCallback()
            >>> callback.on_train_end(None, TrainingState())
        """
        pass

    def on_epoch_begin(self, trainer: Trainer, state: TrainingState) -> None:  # noqa: B027
        """Called at the start of each epoch.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().on_epoch_begin(None, TrainingState(epoch=0))
        """
        pass

    def on_epoch_end(self, trainer: Trainer, state: TrainingState) -> None:  # noqa: B027
        """Called at the end of each epoch.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().on_epoch_end(None, TrainingState(epoch=0))
        """
        pass

    def on_step_begin(self, trainer: Trainer, state: TrainingState) -> None:  # noqa: B027
        """Called at the start of each training step.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().on_step_begin(None, TrainingState(step=1))
        """
        pass

    def on_step_end(  # noqa: B027
        self,
        trainer: Trainer,
        state: TrainingState,
        result: StepResult,
    ) -> None:
        """Called at the end of each training step.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> from distensor.training.trainer import StepResult
            >>> TrainingCallback().on_step_end(None, TrainingState(), StepResult(loss=0.0))
        """
        pass

    def on_checkpoint_save(  # noqa: B027
        self,
        trainer: Trainer,
        state: TrainingState,
        path: str,
    ) -> None:
        """Called after saving a checkpoint.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().on_checkpoint_save(None, TrainingState(), "/tmp/checkpoint.pt")
        """
        pass

    def on_checkpoint_load(  # noqa: B027
        self,
        trainer: Trainer,
        state: TrainingState,
        path: str,
    ) -> None:
        """Called after loading a checkpoint.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().on_checkpoint_load(None, TrainingState(), "/tmp/checkpoint.pt")
        """
        pass

    def should_stop(self, trainer: Trainer, state: TrainingState) -> bool:
        """Return True to request early stopping.

        Called after each step. If any callback returns True, training stops.

        Example:
            >>> from distensor.training.hooks import TrainingCallback, TrainingState
            >>> TrainingCallback().should_stop(None, TrainingState())
            False
        """
        del trainer, state
        return False


class LoggingCallback(TrainingCallback):
    """Callback that logs training progress.

    Args:
        log_every_n_steps: Log every N steps.
        log_level: Logging level (default: INFO).

    Example:
        >>> from distensor.training.hooks import LoggingCallback
        >>> callback = LoggingCallback(log_every_n_steps=5)
        >>> callback._log_every
        5
    """

    def __init__(
        self,
        log_every_n_steps: int = 10,
        log_level: int = logging.INFO,
    ) -> None:
        self._log_every = log_every_n_steps
        self._log_level = log_level
        self._epoch_losses: list[float] = []

    def on_epoch_begin(self, trainer: Trainer, state: TrainingState) -> None:
        del trainer, state
        self._epoch_losses.clear()

    def on_step_end(
        self,
        trainer: Trainer,
        state: TrainingState,
        result: StepResult,
    ) -> None:
        del trainer
        self._epoch_losses.append(result.loss)

        if state.step % self._log_every == 0:
            avg_loss = sum(self._epoch_losses[-self._log_every :]) / min(
                self._log_every, len(self._epoch_losses)
            )
            logger.log(
                self._log_level,
                f"[Step {state.step}] loss={result.loss:.4f} "
                f"avg_loss={avg_loss:.4f} grad_norm={result.grad_norm:.4f}",
            )

    def on_epoch_end(self, trainer: Trainer, state: TrainingState) -> None:
        del trainer
        if self._epoch_losses:
            avg_loss = sum(self._epoch_losses) / len(self._epoch_losses)
            logger.log(
                self._log_level,
                f"[Epoch {state.epoch}] avg_loss={avg_loss:.4f} steps={len(self._epoch_losses)}",
            )


class EarlyStoppingCallback(TrainingCallback):
    """Callback for early stopping based on loss.

    Args:
        patience: Number of steps to wait for improvement.
        min_delta: Minimum change to qualify as improvement.
        check_every_n_steps: Check for improvement every N steps.

    Example:
        >>> from distensor.training.hooks import EarlyStoppingCallback
        >>> callback = EarlyStoppingCallback(patience=20, min_delta=0.01)
        >>> callback._patience
        20
    """

    def __init__(
        self,
        patience: int = 100,
        min_delta: float = 0.0,
        check_every_n_steps: int = 10,
    ) -> None:
        self._patience = patience
        self._min_delta = min_delta
        self._check_every = check_every_n_steps
        self._best_loss: float | None = None
        self._steps_without_improvement = 0
        self._recent_losses: list[float] = []

    def on_train_begin(self, trainer: Trainer, state: TrainingState) -> None:
        del trainer, state
        self._best_loss = None
        self._steps_without_improvement = 0
        self._recent_losses.clear()

    def on_step_end(
        self,
        trainer: Trainer,
        state: TrainingState,
        result: StepResult,
    ) -> None:
        del trainer
        self._recent_losses.append(result.loss)

        if state.step % self._check_every != 0:
            return

        # Compute average loss over check period
        avg_loss = sum(self._recent_losses) / len(self._recent_losses)
        self._recent_losses.clear()

        if self._best_loss is None or avg_loss < self._best_loss - self._min_delta:
            self._best_loss = avg_loss
            self._steps_without_improvement = 0
        else:
            self._steps_without_improvement += self._check_every

    def should_stop(self, trainer: Trainer, state: TrainingState) -> bool:
        del trainer, state
        if self._steps_without_improvement >= self._patience:
            logger.info(f"Early stopping triggered: no improvement for {self._patience} steps")
            return True
        return False
