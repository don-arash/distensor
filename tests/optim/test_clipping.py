"""Tests for gradient clipping utilities."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.optim.clipping import (
    ClipType,
    check_grad_health,
    clip_grad_norm,
    clip_grad_value,
    compute_global_grad_norm,
    compute_grad_norm,
)
from distensor.primitives import CollectiveContext, Participant


class ComputeGradNormTest(absltest.TestCase):
    """Tests for compute_grad_norm function."""

    def test_basic_l2_norm(self) -> None:
        """Test basic L2 gradient norm computation."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        norm = compute_grad_norm(model.parameters())
        self.assertGreater(norm.item(), 0)

    def test_empty_gradients(self) -> None:
        """Test with no gradients."""
        model = nn.Linear(10, 5)
        norm = compute_grad_norm(model.parameters())
        self.assertEqual(norm.item(), 0.0)

    def test_inf_norm(self) -> None:
        """Test inf norm computation."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        norm = compute_grad_norm(model.parameters(), norm_type=float("inf"))
        self.assertGreater(norm.item(), 0)

    def test_l1_norm(self) -> None:
        """Test L1 norm computation."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        norm = compute_grad_norm(model.parameters(), norm_type=1.0)
        self.assertGreater(norm.item(), 0)


class ComputeGlobalGradNormTest(absltest.TestCase):
    """Tests for compute_global_grad_norm function."""

    def test_single_worker(self) -> None:
        """Test with single worker (no context)."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        local_norm = compute_grad_norm(model.parameters())
        global_norm = compute_global_grad_norm(model.parameters(), context=None)

        self.assertAlmostEqual(local_norm.item(), global_norm.item(), places=5)

    def test_with_context_single_worker(self) -> None:
        """Test with context but single worker."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        participants = [Participant(worker_id="w0", rank=0)]
        context = CollectiveContext(participants=participants)

        local_norm = compute_grad_norm(model.parameters())
        global_norm = compute_global_grad_norm(model.parameters(), context=context)

        self.assertAlmostEqual(local_norm.item(), global_norm.item(), places=5)


class ClipGradNormTest(absltest.TestCase):
    """Tests for clip_grad_norm function."""

    def test_clips_when_above_threshold(self) -> None:
        """Test that gradients are clipped when above threshold."""
        model = nn.Linear(10, 5)
        # Create large gradients
        with torch.no_grad():
            model.weight.grad = torch.ones(5, 10) * 10.0
            model.bias.grad = torch.ones(5) * 10.0

        original_norm = compute_grad_norm(model.parameters())
        self.assertGreater(original_norm.item(), 1.0)

        clip_grad_norm(model.parameters(), max_norm=1.0)

        clipped_norm = compute_grad_norm(model.parameters())
        self.assertLessEqual(clipped_norm.item(), 1.0 + 1e-5)

    def test_no_clip_when_below_threshold(self) -> None:
        """Test that gradients aren't modified when below threshold."""
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.grad = torch.ones(2, 2) * 0.1
            model.bias.grad = torch.ones(2) * 0.1

        original_norm = compute_grad_norm(model.parameters())
        self.assertLess(original_norm.item(), 1.0)

        clip_grad_norm(model.parameters(), max_norm=10.0)

        # Should be approximately unchanged
        clipped_norm = compute_grad_norm(model.parameters())
        self.assertAlmostEqual(original_norm.item(), clipped_norm.item(), places=5)

    def test_returns_original_norm(self) -> None:
        """Test that the function returns the original gradient norm."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        expected_norm = compute_grad_norm(model.parameters())
        returned_norm = clip_grad_norm(model.parameters(), max_norm=1.0)

        self.assertAlmostEqual(expected_norm.item(), returned_norm.item(), places=5)


class ClipGradValueTest(absltest.TestCase):
    """Tests for clip_grad_value function."""

    def test_clips_values(self) -> None:
        """Test that values are clipped to range."""
        model = nn.Linear(5, 3)
        with torch.no_grad():
            model.weight.grad = torch.tensor([[10.0, -10.0, 5.0, -5.0, 2.0]] * 3)
            model.bias.grad = torch.tensor([10.0, -10.0, 0.5])

        clip_grad_value(model.parameters(), clip_value=3.0)

        self.assertTrue((model.weight.grad <= 3.0).all())
        self.assertTrue((model.weight.grad >= -3.0).all())
        self.assertTrue((model.bias.grad <= 3.0).all())
        self.assertTrue((model.bias.grad >= -3.0).all())

    def test_preserves_small_values(self) -> None:
        """Test that small values are preserved."""
        model = nn.Linear(5, 3)
        with torch.no_grad():
            model.weight.grad = torch.ones(3, 5) * 0.5
            model.bias.grad = torch.ones(3) * 0.5

        clip_grad_value(model.parameters(), clip_value=3.0)

        self.assertTrue(torch.allclose(model.weight.grad, torch.ones(3, 5) * 0.5))


class CheckGradHealthTest(absltest.TestCase):
    """Tests for check_grad_health function."""

    def test_healthy_gradients(self) -> None:
        """Test that healthy gradients return True."""
        model = nn.Linear(10, 5)
        x = torch.randn(4, 10)
        y = model(x)
        y.sum().backward()

        is_healthy, stats = check_grad_health(model.parameters())

        self.assertTrue(is_healthy)
        self.assertEqual(stats["nan_count"], 0)
        self.assertEqual(stats["inf_count"], 0)
        self.assertGreater(stats["total_params"], 0)

    def test_nan_gradients(self) -> None:
        """Test that NaN gradients are detected."""
        model = nn.Linear(10, 5)
        with torch.no_grad():
            model.weight.grad = torch.ones(5, 10)
            model.weight.grad[0, 0] = float("nan")
            model.bias.grad = torch.ones(5)

        is_healthy, stats = check_grad_health(model.parameters())

        self.assertFalse(is_healthy)
        self.assertEqual(stats["nan_count"], 1)

    def test_inf_gradients(self) -> None:
        """Test that Inf gradients are detected."""
        model = nn.Linear(10, 5)
        with torch.no_grad():
            model.weight.grad = torch.ones(5, 10)
            model.bias.grad = torch.ones(5)
            model.bias.grad[0] = float("inf")

        is_healthy, stats = check_grad_health(model.parameters())

        self.assertFalse(is_healthy)
        self.assertEqual(stats["inf_count"], 1)

    def test_no_gradients(self) -> None:
        """Test with no gradients."""
        model = nn.Linear(10, 5)
        is_healthy, stats = check_grad_health(model.parameters())

        self.assertTrue(is_healthy)
        self.assertEqual(stats["total_params"], 0)


class ClipTypeTest(absltest.TestCase):
    """Tests for ClipType enum."""

    def test_values(self) -> None:
        """Test enum values."""
        self.assertEqual(ClipType.NORM.value, "norm")
        self.assertEqual(ClipType.VALUE.value, "value")


if __name__ == "__main__":
    absltest.main()

