"""Learning rate scheduler wrappers for distributed training.

Provides LR schedulers that work correctly with distributed training,
ensuring consistent learning rates across all workers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler  # noqa: TC002 - used at runtime

if TYPE_CHECKING:
    from distensor.optim.distributed import DistributedOptimizer


class DistributedLRScheduler:
    """Wrapper for LR schedulers in distributed training.

    Ensures LR scheduler state is consistent across workers and integrates
    with checkpoint save/load.

    Attributes:
        base_scheduler: The wrapped PyTorch LR scheduler
        optimizer: Reference to DistributedOptimizer

    Example:
        >>> from torch.optim.lr_scheduler import CosineAnnealingLR
        >>> from distensor.optim import DistributedOptimizer, DistributedLRScheduler
        >>>
        >>> optimizer = DistributedOptimizer(base_opt, model)
        >>> base_scheduler = CosineAnnealingLR(optimizer.base_optimizer, T_max=100)
        >>> scheduler = DistributedLRScheduler(base_scheduler, optimizer)
        >>>
        >>> # Training loop
        >>> for epoch in range(100):
        ...     train_epoch()
        ...     scheduler.step()
    """

    def __init__(
        self,
        base_scheduler: LRScheduler,
        optimizer: DistributedOptimizer,
    ) -> None:
        """Initialize DistributedLRScheduler.

        Args:
            base_scheduler: PyTorch LR scheduler to wrap
            optimizer: DistributedOptimizer being scheduled
        """
        self._base_scheduler = base_scheduler
        self._optimizer = optimizer

    @property
    def base_scheduler(self) -> LRScheduler:
        """Get the wrapped LR scheduler."""
        return self._base_scheduler

    @property
    def optimizer(self) -> DistributedOptimizer:
        """Get the DistributedOptimizer."""
        return self._optimizer

    def step(self, epoch: int | None = None) -> None:
        """Advance the scheduler by one step.

        In distributed mode, this should be called on all workers
        to maintain consistency.

        Args:
            epoch: Optional epoch number for schedulers that use it
        """
        if epoch is not None:
            self._base_scheduler.step(epoch)
        else:
            self._base_scheduler.step()

    def get_last_lr(self) -> list[float]:
        """Get the last computed learning rates.

        Returns:
            List of learning rates for each param group
        """
        return self._base_scheduler.get_last_lr()

    def get_lr(self) -> list[float]:
        """Get current learning rates.

        Returns:
            List of learning rates for each param group
        """
        return [group["lr"] for group in self._optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        """Get scheduler state for checkpointing.

        Returns:
            State dict from base scheduler
        """
        return self._base_scheduler.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load scheduler state from checkpoint.

        Args:
            state_dict: State dict from previous checkpoint
        """
        self._base_scheduler.load_state_dict(state_dict)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"DistributedLRScheduler(\n"
            f"  base_scheduler={self._base_scheduler.__class__.__name__},\n"
            f"  last_lr={self.get_last_lr()},\n"
            f")"
        )


def create_cosine_annealing_lr(
    optimizer: DistributedOptimizer,
    T_max: int,
    eta_min: float = 0.0,
    last_epoch: int = -1,
) -> DistributedLRScheduler:
    """Create a cosine annealing LR scheduler.

    Convenience function that creates CosineAnnealingLR wrapped in
    DistributedLRScheduler.

    Args:
        optimizer: DistributedOptimizer to schedule
        T_max: Maximum number of epochs/iterations
        eta_min: Minimum learning rate
        last_epoch: Last epoch number (-1 to start fresh)

    Returns:
        Configured DistributedLRScheduler
    """
    base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer,
        T_max=T_max,
        eta_min=eta_min,
        last_epoch=last_epoch,
    )
    return DistributedLRScheduler(base_scheduler, optimizer)


def create_linear_warmup_lr(
    optimizer: DistributedOptimizer,
    warmup_steps: int,
    start_factor: float = 0.01,
    end_factor: float = 1.0,
) -> DistributedLRScheduler:
    """Create a linear warmup LR scheduler.

    Learning rate increases linearly from start_factor * base_lr to
    end_factor * base_lr over warmup_steps.

    Args:
        optimizer: DistributedOptimizer to schedule
        warmup_steps: Number of warmup steps
        start_factor: Initial LR multiplier
        end_factor: Final LR multiplier after warmup

    Returns:
        Configured DistributedLRScheduler
    """
    base_scheduler = optim.lr_scheduler.LinearLR(
        optimizer.base_optimizer,
        start_factor=start_factor,
        end_factor=end_factor,
        total_iters=warmup_steps,
    )
    return DistributedLRScheduler(base_scheduler, optimizer)


def create_one_cycle_lr(
    optimizer: DistributedOptimizer,
    max_lr: float | list[float],
    total_steps: int,
    pct_start: float = 0.3,
    anneal_strategy: str = "cos",
    div_factor: float = 25.0,
    final_div_factor: float = 10000.0,
) -> DistributedLRScheduler:
    """Create a OneCycleLR scheduler.

    Implements the 1cycle learning rate policy with warmup and annealing.

    Args:
        optimizer: DistributedOptimizer to schedule
        max_lr: Maximum LR (or list for each param group)
        total_steps: Total number of training steps
        pct_start: Percentage of cycle spent increasing LR
        anneal_strategy: Annealing strategy ("cos" or "linear")
        div_factor: Initial LR = max_lr / div_factor
        final_div_factor: Final LR = initial_lr / final_div_factor

    Returns:
        Configured DistributedLRScheduler
    """
    base_scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer.base_optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy=anneal_strategy,
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )
    return DistributedLRScheduler(base_scheduler, optimizer)


def create_warmup_cosine_lr(
    optimizer: DistributedOptimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 0.0,
) -> DistributedLRScheduler:
    """Create warmup + cosine annealing scheduler.

    Linear warmup followed by cosine annealing. Common in transformer training.

    Args:
        optimizer: DistributedOptimizer to schedule
        warmup_steps: Number of warmup steps
        total_steps: Total training steps
        min_lr: Minimum learning rate at end

    Returns:
        Configured DistributedLRScheduler with chained schedulers
    """
    warmup = optim.lr_scheduler.LinearLR(
        optimizer.base_optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=min_lr,
    )
    base_scheduler = optim.lr_scheduler.SequentialLR(
        optimizer.base_optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )
    return DistributedLRScheduler(base_scheduler, optimizer)


def create_step_lr(
    optimizer: DistributedOptimizer,
    step_size: int,
    gamma: float = 0.1,
    last_epoch: int = -1,
) -> DistributedLRScheduler:
    """Create a step decay LR scheduler.

    Decays LR by gamma every step_size epochs.

    Args:
        optimizer: DistributedOptimizer to schedule
        step_size: Period of LR decay
        gamma: Multiplicative factor of LR decay
        last_epoch: Last epoch number

    Returns:
        Configured DistributedLRScheduler
    """
    base_scheduler = optim.lr_scheduler.StepLR(
        optimizer.base_optimizer,
        step_size=step_size,
        gamma=gamma,
        last_epoch=last_epoch,
    )
    return DistributedLRScheduler(base_scheduler, optimizer)

