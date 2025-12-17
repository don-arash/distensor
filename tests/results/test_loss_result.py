"""Tests for results.loss_result module."""

from absl.testing import absltest

from distensor.core.exceptions import TrainingError
from distensor.results.attribution import Attribution
from distensor.results.loss_result import LossResult
from distensor.results.timing import Timing


class LossResultCreationTest(absltest.TestCase):
    """Tests for LossResult dataclass creation."""

    def test_minimal_creation(self) -> None:
        """Test creating with minimal required fields."""
        result = LossResult(loss=0.5, gradient_norm=1.0)
        self.assertEqual(result.loss, 0.5)
        self.assertEqual(result.gradient_norm, 1.0)
        self.assertEqual(result.step, 0)
        self.assertEqual(result.micro_batch_losses, ())

    def test_full_creation(self) -> None:
        """Test creating with all fields."""
        attribution = Attribution(dp_replicas_used=(0, 1))
        timing = Timing(total_ms=100.0, forward_ms=50.0)
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            step=100,
            micro_batch_losses=(0.4, 0.5, 0.6),
            attribution=attribution,
            timing=timing,
        )
        self.assertEqual(result.step, 100)
        self.assertEqual(result.micro_batch_losses, (0.4, 0.5, 0.6))
        self.assertEqual(result.attribution.dp_replicas_used, (0, 1))
        self.assertEqual(result.timing.total_ms, 100.0)

    def test_frozen(self) -> None:
        """Test dataclass is frozen."""
        result = LossResult(loss=0.5, gradient_norm=1.0)
        with self.assertRaises(AttributeError):
            result.loss = 0.6  # type: ignore[misc]


class LossResultIsValidTest(absltest.TestCase):
    """Tests for is_valid method."""

    def test_valid_result(self) -> None:
        """Test valid result returns True."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            micro_batch_losses=(0.4, 0.5, 0.6),
        )
        self.assertTrue(result.is_valid())

    def test_nan_loss(self) -> None:
        """Test NaN loss returns False."""
        result = LossResult(loss=float("nan"), gradient_norm=1.0)
        self.assertFalse(result.is_valid())

    def test_inf_loss(self) -> None:
        """Test Inf loss returns False."""
        result = LossResult(loss=float("inf"), gradient_norm=1.0)
        self.assertFalse(result.is_valid())

    def test_negative_inf_loss(self) -> None:
        """Test -Inf loss returns False."""
        result = LossResult(loss=float("-inf"), gradient_norm=1.0)
        self.assertFalse(result.is_valid())

    def test_nan_gradient_norm(self) -> None:
        """Test NaN gradient_norm returns False."""
        result = LossResult(loss=0.5, gradient_norm=float("nan"))
        self.assertFalse(result.is_valid())

    def test_inf_gradient_norm(self) -> None:
        """Test Inf gradient_norm returns False."""
        result = LossResult(loss=0.5, gradient_norm=float("inf"))
        self.assertFalse(result.is_valid())

    def test_nan_micro_batch_loss(self) -> None:
        """Test NaN in micro_batch_losses returns False."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            micro_batch_losses=(0.4, float("nan"), 0.6),
        )
        self.assertFalse(result.is_valid())

    def test_inf_micro_batch_loss(self) -> None:
        """Test Inf in micro_batch_losses returns False."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            micro_batch_losses=(0.4, float("inf"), 0.6),
        )
        self.assertFalse(result.is_valid())


class LossResultRaiseIfBadTest(absltest.TestCase):
    """Tests for raise_if_bad method."""

    def test_valid_does_not_raise(self) -> None:
        """Test valid result does not raise."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            micro_batch_losses=(0.4, 0.5, 0.6),
        )
        # Should not raise
        result.raise_if_bad()

    def test_nan_loss_raises(self) -> None:
        """Test NaN loss raises TrainingError."""
        result = LossResult(loss=float("nan"), gradient_norm=1.0, step=42)
        with self.assertRaises(TrainingError) as ctx:
            result.raise_if_bad()
        self.assertIn("nan", str(ctx.exception).lower())
        self.assertIn("step 42", str(ctx.exception).lower())

    def test_inf_loss_raises(self) -> None:
        """Test Inf loss raises TrainingError."""
        result = LossResult(loss=float("inf"), gradient_norm=1.0)
        with self.assertRaises(TrainingError) as ctx:
            result.raise_if_bad()
        self.assertIn("inf", str(ctx.exception).lower())

    def test_nan_gradient_norm_raises(self) -> None:
        """Test NaN gradient_norm raises TrainingError."""
        result = LossResult(loss=0.5, gradient_norm=float("nan"))
        with self.assertRaises(TrainingError) as ctx:
            result.raise_if_bad()
        self.assertIn("gradient_norm", str(ctx.exception))

    def test_nan_micro_batch_raises(self) -> None:
        """Test NaN micro_batch_loss raises TrainingError."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            micro_batch_losses=(0.4, float("nan"), 0.6),
        )
        with self.assertRaises(TrainingError) as ctx:
            result.raise_if_bad()
        self.assertIn("micro_batch_losses", str(ctx.exception))
        self.assertIn("1", str(ctx.exception))  # Index 1

    def test_error_details(self) -> None:
        """Test error includes useful details."""
        attribution = Attribution(
            workers_by_stage={0: ("worker-abc",)},
            stage_forward_times_ms={0: 50.0},
        )
        result = LossResult(
            loss=float("nan"),
            gradient_norm=1.0,
            step=100,
            attribution=attribution,
        )
        with self.assertRaises(TrainingError) as ctx:
            result.raise_if_bad()
        err = ctx.exception
        self.assertEqual(err.details["step"], 100)
        self.assertIn("worker-abc", err.details["workers"])


class LossResultToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        result = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            step=42,
            micro_batch_losses=(0.4, 0.5, 0.6),
        )
        d = result.to_dict()
        self.assertEqual(d["loss"], 0.5)
        self.assertEqual(d["gradient_norm"], 1.0)
        self.assertEqual(d["step"], 42)
        self.assertEqual(d["micro_batch_losses"], [0.4, 0.5, 0.6])
        self.assertTrue(d["is_valid"])
        self.assertIn("attribution", d)
        self.assertIn("timing", d)


class LossResultFromDictTest(absltest.TestCase):
    """Tests for from_dict method."""

    def test_from_dict(self) -> None:
        """Test from_dict deserialization."""
        d = {
            "loss": 0.5,
            "gradient_norm": 1.0,
            "step": 42,
            "micro_batch_losses": [0.4, 0.5, 0.6],
            "attribution": {
                "dp_replicas_used": [0, 1],
                "workers_by_stage": {"0": ["w1"]},
            },
            "timing": {
                "total_ms": 100.0,
                "forward_ms": 50.0,
            },
        }
        result = LossResult.from_dict(d)
        self.assertEqual(result.loss, 0.5)
        self.assertEqual(result.gradient_norm, 1.0)
        self.assertEqual(result.step, 42)
        self.assertEqual(result.micro_batch_losses, (0.4, 0.5, 0.6))
        self.assertEqual(result.attribution.dp_replicas_used, (0, 1))
        self.assertEqual(result.timing.total_ms, 100.0)

    def test_from_dict_defaults(self) -> None:
        """Test from_dict with missing fields uses defaults."""
        d = {"loss": 0.5, "gradient_norm": 1.0}
        result = LossResult.from_dict(d)
        self.assertEqual(result.step, 0)
        self.assertEqual(result.micro_batch_losses, ())


class LossResultRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        attribution = Attribution(
            dp_replicas_used=(0, 1),
            workers_by_stage={0: ("w1",)},
            stage_forward_times_ms={0: 50.0},
        )
        timing = Timing(total_ms=100.0, forward_ms=50.0, backward_ms=30.0)
        original = LossResult(
            loss=0.5,
            gradient_norm=1.0,
            step=100,
            micro_batch_losses=(0.4, 0.5, 0.6),
            attribution=attribution,
            timing=timing,
        )
        d = original.to_dict()
        restored = LossResult.from_dict(d)

        self.assertEqual(restored.loss, original.loss)
        self.assertEqual(restored.gradient_norm, original.gradient_norm)
        self.assertEqual(restored.step, original.step)
        self.assertEqual(restored.micro_batch_losses, original.micro_batch_losses)
        self.assertEqual(
            restored.attribution.dp_replicas_used, original.attribution.dp_replicas_used
        )
        self.assertEqual(restored.timing.total_ms, original.timing.total_ms)


if __name__ == "__main__":
    absltest.main()
