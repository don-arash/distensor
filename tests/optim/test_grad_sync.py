"""Tests for gradient synchronization."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.optim.grad_sync import (
    GradientBucket,
    GradientSynchronizer,
    SyncStats,
    create_dp_context,
)
from distensor.primitives import CollectiveContext, Participant
from distensor.sync.groups import DPGroup, WorkerPosition


class SyncStatsTest(absltest.TestCase):
    """Tests for SyncStats dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        stats = SyncStats()
        self.assertEqual(stats.grad_norm_before, 0.0)
        self.assertEqual(stats.grad_norm_after, 0.0)
        self.assertEqual(stats.num_params, 0)

    def test_to_dict(self) -> None:
        """Test serialization."""
        stats = SyncStats(
            grad_norm_before=1.0,
            grad_norm_after=0.5,
            num_params=10,
            total_elements=1000,
        )
        d = stats.to_dict()
        self.assertEqual(d["grad_norm_before"], 1.0)
        self.assertEqual(d["num_params"], 10)


class GradientBucketTest(absltest.TestCase):
    """Tests for GradientBucket class."""

    def test_add_param(self) -> None:
        """Test adding parameters to bucket."""
        bucket = GradientBucket()
        model = nn.Linear(10, 5)
        model.weight.grad = torch.randn(5, 10)
        model.bias.grad = torch.randn(5)

        bucket.add_param(model.weight)
        bucket.add_param(model.bias)

        self.assertEqual(len(bucket.params), 2)
        expected_size = 50 * 4 + 5 * 4  # float32
        self.assertEqual(bucket.size_bytes, expected_size)

    def test_flatten_unflatten(self) -> None:
        """Test flatten and unflatten operations."""
        bucket = GradientBucket()
        model = nn.Linear(10, 5)
        model.weight.grad = torch.randn(5, 10)
        model.bias.grad = torch.randn(5)

        bucket.add_param(model.weight)
        bucket.add_param(model.bias)

        # Store original gradients
        orig_weight_grad = model.weight.grad.clone()
        orig_bias_grad = model.bias.grad.clone()

        # Flatten
        flat = bucket.flatten()
        self.assertEqual(flat.numel(), 55)

        # Modify flat tensor
        flat.mul_(2.0)

        # Unflatten
        bucket.unflatten(flat)

        self.assertTrue(torch.allclose(model.weight.grad, orig_weight_grad * 2))
        self.assertTrue(torch.allclose(model.bias.grad, orig_bias_grad * 2))


class GradientSynchronizerTest(absltest.TestCase):
    """Tests for GradientSynchronizer class."""

    def test_single_worker_no_sync(self) -> None:
        """Test that single worker doesn't actually sync."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        # Store original gradients
        orig_weight = model.weight.grad.clone()
        orig_bias = model.bias.grad.clone()

        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        synchronizer = GradientSynchronizer()
        stats = synchronizer.sync_gradients(model.parameters(), context)

        # Gradients should be unchanged
        self.assertTrue(torch.allclose(model.weight.grad, orig_weight))
        self.assertTrue(torch.allclose(model.bias.grad, orig_bias))
        self.assertEqual(stats.num_params, 2)

    def test_per_param_sync(self) -> None:
        """Test per-parameter sync (no bucketing)."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        synchronizer = GradientSynchronizer(bucket_size_mb=0)
        stats = synchronizer.sync_gradients(model.parameters(), context)

        self.assertEqual(stats.num_params, 2)

    def test_bucketed_sync(self) -> None:
        """Test bucketed sync."""
        model = nn.Sequential(
            nn.Linear(100, 100),
            nn.Linear(100, 100),
            nn.Linear(100, 100),
        )
        x = torch.randn(4, 100)
        y = model(x)
        y.sum().backward()

        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        # Small bucket size to force multiple buckets
        synchronizer = GradientSynchronizer(bucket_size_mb=0.001)
        stats = synchronizer.sync_gradients(model.parameters(), context)

        self.assertEqual(stats.num_params, 6)  # 3 weights + 3 biases

    def test_sync_with_no_gradients(self) -> None:
        """Test sync when no parameters have gradients."""
        model = nn.Linear(10, 5)
        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        synchronizer = GradientSynchronizer()
        stats = synchronizer.sync_gradients(model.parameters(), context)

        self.assertEqual(stats.num_params, 0)

    def test_different_algorithms(self) -> None:
        """Test with different AllReduce algorithms."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        for algo in ["ring", "tree", "direct"]:
            synchronizer = GradientSynchronizer(algorithm=algo)
            stats = synchronizer.sync_gradients(model.parameters(), context)
            self.assertEqual(stats.num_params, 2)


class CreateDPContextTest(absltest.TestCase):
    """Tests for create_dp_context function."""

    def test_creates_context(self) -> None:
        """Test context creation from DPGroup."""
        workers = (
            WorkerPosition(worker_id="w0", dp_rank=0, tp_rank=0, pp_stage=0),
            WorkerPosition(worker_id="w1", dp_rank=1, tp_rank=0, pp_stage=0),
        )
        dp_group = DPGroup(tp_rank=0, pp_stage=0, workers=workers)

        context = create_dp_context(dp_group)

        self.assertEqual(context.world_size, 2)
        self.assertEqual(context.participants[0].worker_id, "w0")
        self.assertEqual(context.participants[1].worker_id, "w1")


if __name__ == "__main__":
    absltest.main()

