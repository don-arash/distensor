"""Tests for LR scheduler wrappers."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.nn import DistributedModel, StageMapping
from distensor.optim import DistributedOptimizer
from distensor.optim.schedulers import (
    DistributedLRScheduler,
    create_cosine_annealing_lr,
    create_linear_warmup_lr,
    create_one_cycle_lr,
    create_step_lr,
    create_warmup_cosine_lr,
)


class SimpleModel(nn.Module):
    """Simple test model."""

    def __init__(self) -> None:
        super().__init__()
        self.layer0 = nn.Linear(10, 20)
        self.layer1 = nn.Linear(20, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = torch.relu(x)
        return self.layer1(x)


def create_optimizer() -> DistributedOptimizer:
    """Create optimizer for testing."""
    model = SimpleModel()
    config = ParallelConfig(pipeline_parallel=2)
    mapping = StageMapping.from_dict(
        {
            0: ["layer0"],
            1: ["layer1"],
        }
    )
    dist_model = DistributedModel(model, config, mapping)
    base_opt = torch.optim.Adam(dist_model.parameters(), lr=0.01)
    return DistributedOptimizer(base_opt, dist_model)


class DistributedLRSchedulerTest(absltest.TestCase):
    """Tests for DistributedLRScheduler class."""

    def test_create(self) -> None:
        """Test basic creation."""
        optimizer = create_optimizer()
        base_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer.base_optimizer,
            step_size=10,
        )
        scheduler = DistributedLRScheduler(base_scheduler, optimizer)

        self.assertEqual(scheduler.base_scheduler, base_scheduler)
        self.assertEqual(scheduler.optimizer, optimizer)

    def test_step(self) -> None:
        """Test step method."""
        optimizer = create_optimizer()
        base_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer.base_optimizer,
            step_size=1,
            gamma=0.1,
        )
        scheduler = DistributedLRScheduler(base_scheduler, optimizer)

        initial_lr = scheduler.get_lr()[0]
        scheduler.step()
        new_lr = scheduler.get_lr()[0]

        self.assertLess(new_lr, initial_lr)

    def test_get_last_lr(self) -> None:
        """Test get_last_lr method."""
        optimizer = create_optimizer()
        base_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer.base_optimizer,
            step_size=10,
        )
        scheduler = DistributedLRScheduler(base_scheduler, optimizer)

        last_lr = scheduler.get_last_lr()
        self.assertEqual(len(last_lr), 1)
        self.assertEqual(last_lr[0], 0.01)

    def test_state_dict(self) -> None:
        """Test state dict save/load."""
        optimizer = create_optimizer()
        base_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer.base_optimizer,
            step_size=5,
            gamma=0.5,
        )
        scheduler = DistributedLRScheduler(base_scheduler, optimizer)

        # Step a few times (step scheduler after stepping optimizer to avoid warning)
        for _ in range(7):
            # Simulate optimizer step
            optimizer.base_optimizer.step()
            scheduler.step()

        state = scheduler.state_dict()

        # Create new scheduler
        optimizer2 = create_optimizer()
        base_scheduler2 = torch.optim.lr_scheduler.StepLR(
            optimizer2.base_optimizer,
            step_size=5,
            gamma=0.5,
        )
        scheduler2 = DistributedLRScheduler(base_scheduler2, optimizer2)

        scheduler2.load_state_dict(state)

        # After loading state, the internal state matches
        # But get_lr() reflects param_groups which weren't synced
        # Check that the state dict's last_epoch matches
        self.assertEqual(
            scheduler.state_dict()["last_epoch"],
            scheduler2.state_dict()["last_epoch"],
        )


class CreateCosineAnnealingLRTest(absltest.TestCase):
    """Tests for create_cosine_annealing_lr function."""

    def test_creates_scheduler(self) -> None:
        """Test scheduler creation."""
        optimizer = create_optimizer()
        scheduler = create_cosine_annealing_lr(optimizer, T_max=100)

        self.assertIsInstance(scheduler, DistributedLRScheduler)
        self.assertEqual(scheduler.get_lr()[0], 0.01)

    def test_lr_decreases(self) -> None:
        """Test that LR decreases over time."""
        optimizer = create_optimizer()
        scheduler = create_cosine_annealing_lr(optimizer, T_max=100, eta_min=0.001)

        initial_lr = scheduler.get_lr()[0]

        for _ in range(50):
            scheduler.step()

        mid_lr = scheduler.get_lr()[0]
        self.assertLess(mid_lr, initial_lr)


class CreateLinearWarmupLRTest(absltest.TestCase):
    """Tests for create_linear_warmup_lr function."""

    def test_creates_scheduler(self) -> None:
        """Test scheduler creation."""
        optimizer = create_optimizer()
        scheduler = create_linear_warmup_lr(
            optimizer,
            warmup_steps=100,
        )

        self.assertIsInstance(scheduler, DistributedLRScheduler)

    def test_warmup_increases_lr(self) -> None:
        """Test that LR increases during warmup."""
        optimizer = create_optimizer()
        scheduler = create_linear_warmup_lr(
            optimizer,
            warmup_steps=100,
            start_factor=0.1,
            end_factor=1.0,
        )

        lrs = []
        for _ in range(50):
            lrs.append(scheduler.get_lr()[0])
            scheduler.step()

        # LR should be increasing during warmup
        self.assertLess(lrs[0], lrs[-1])


class CreateOneCycleLRTest(absltest.TestCase):
    """Tests for create_one_cycle_lr function."""

    def test_creates_scheduler(self) -> None:
        """Test scheduler creation."""
        optimizer = create_optimizer()
        scheduler = create_one_cycle_lr(
            optimizer,
            max_lr=0.1,
            total_steps=100,
        )

        self.assertIsInstance(scheduler, DistributedLRScheduler)


class CreateWarmupCosineLRTest(absltest.TestCase):
    """Tests for create_warmup_cosine_lr function."""

    def test_creates_scheduler(self) -> None:
        """Test scheduler creation."""
        optimizer = create_optimizer()
        scheduler = create_warmup_cosine_lr(
            optimizer,
            warmup_steps=10,
            total_steps=100,
        )

        self.assertIsInstance(scheduler, DistributedLRScheduler)

    def test_warmup_then_decay(self) -> None:
        """Test warmup phase followed by decay."""
        optimizer = create_optimizer()
        scheduler = create_warmup_cosine_lr(
            optimizer,
            warmup_steps=10,
            total_steps=100,
            min_lr=0.001,
        )

        lrs = []
        for _ in range(50):
            lrs.append(scheduler.get_lr()[0])
            scheduler.step()

        # LR should increase during warmup then decrease
        # Check warmup: LR at step 10 > LR at step 0
        self.assertGreater(lrs[9], lrs[0])
        # Check decay: LR at step 49 < peak LR
        self.assertLess(lrs[49], max(lrs[:15]))


class CreateStepLRTest(absltest.TestCase):
    """Tests for create_step_lr function."""

    def test_creates_scheduler(self) -> None:
        """Test scheduler creation."""
        optimizer = create_optimizer()
        scheduler = create_step_lr(optimizer, step_size=10, gamma=0.1)

        self.assertIsInstance(scheduler, DistributedLRScheduler)

    def test_step_decay(self) -> None:
        """Test step decay."""
        optimizer = create_optimizer()
        scheduler = create_step_lr(optimizer, step_size=5, gamma=0.5)

        initial_lr = scheduler.get_lr()[0]

        for _ in range(5):
            scheduler.step()

        new_lr = scheduler.get_lr()[0]
        self.assertAlmostEqual(new_lr, initial_lr * 0.5, places=5)


class SchedulerReprTest(absltest.TestCase):
    """Tests for scheduler string representation."""

    def test_repr(self) -> None:
        """Test __repr__ method."""
        optimizer = create_optimizer()
        scheduler = create_cosine_annealing_lr(optimizer, T_max=100)

        repr_str = repr(scheduler)
        self.assertIn("DistributedLRScheduler", repr_str)


if __name__ == "__main__":
    absltest.main()
