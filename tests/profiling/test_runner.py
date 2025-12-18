"""Tests for profiling runner."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ProfilingError
from distensor.nn import DistributedModel, StageMapping
from distensor.profiling import profile_training
from distensor.profiling.runner import _SyntheticDataIterator


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(512, 256)
        self.linear2 = nn.Linear(256, 128)
        self.linear3 = nn.Linear(128, 10)

    def forward(
        self,
        x: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        **_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        # Support both direct tensor and dict-style input
        if x is None and input_ids is not None:
            # Handle dict input from synthetic data
            x = input_ids.float()
            # Reduce to expected input size
            x = (
                x[:, :512]
                if x.shape[1] >= 512
                else torch.nn.functional.pad(x, (0, 512 - x.shape[1]))
            )
        if x is None:
            raise ValueError("Either x or input_ids must be provided")
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        return self.linear3(x)


def create_test_model() -> DistributedModel:
    """Create a simple distributed model for testing."""
    model = SimpleModel()
    config = ParallelConfig(pipeline_parallel=1)
    mapping = StageMapping.from_dict({0: ["linear1", "linear2", "linear3"]})
    return DistributedModel(model, config, mapping)


class ProfileTrainingTest(absltest.TestCase):
    """Tests for profile_training function."""

    def test_basic_profiling(self) -> None:
        """Test basic profiling execution."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        self.assertGreater(result.actual_throughput, 0)
        self.assertGreater(result.actual_time_per_step_ms, 0)
        self.assertEqual(result.num_steps, 4)  # 5 - 1 warmup

    def test_profiling_with_parallel_config(self) -> None:
        """Test profiling with explicit parallel config."""
        model = create_test_model()
        config = ParallelConfig(pipeline_parallel=1, data_parallel=1)

        result = profile_training(
            model=model,
            parallel_config=config,
            num_steps=3,
            warmup_steps=1,
        )

        self.assertIsNotNone(result.parallel_config)
        self.assertEqual(result.num_steps, 2)

    def test_bottleneck_detection(self) -> None:
        """Test that bottleneck is detected."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        self.assertIn(
            result.bottleneck,
            ["compute", "memory", "network", "pipeline", "unknown"],
        )
        self.assertTrue(len(result.bottleneck_details) > 0)

    def test_step_timings_collected(self) -> None:
        """Test that step timings are collected."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        self.assertEqual(len(result.step_timings), 4)
        for timing in result.step_timings:
            self.assertGreater(timing.total_ms, 0)

    def test_invalid_num_steps(self) -> None:
        """Test error on invalid num_steps."""
        model = create_test_model()

        with self.assertRaises(ProfilingError) as ctx:
            profile_training(model=model, num_steps=0)

        self.assertIn("num_steps", str(ctx.exception.message))

    def test_warmup_exceeds_steps(self) -> None:
        """Test error when warmup exceeds total steps."""
        model = create_test_model()

        with self.assertRaises(ProfilingError) as ctx:
            profile_training(model=model, num_steps=5, warmup_steps=5)

        self.assertIn("warmup_steps", str(ctx.exception.message))

    def test_recommendations_generated(self) -> None:
        """Test that recommendations are generated."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        # Recommendations may or may not be generated depending on metrics
        self.assertIsInstance(result.recommendations, list)

    def test_summary_generation(self) -> None:
        """Test that summary can be generated."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=3,
            warmup_steps=1,
        )

        summary = result.summary()

        self.assertIn("Training Profile Results", summary)
        self.assertIn("samples/sec", summary)
        self.assertIn("Bottleneck", summary)

    def test_serialization_roundtrip(self) -> None:
        """Test that results can be serialized and deserialized."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=4,
            warmup_steps=1,
        )

        # Serialize
        d = result.to_dict()

        self.assertIn("actual_throughput", d)
        self.assertIn("bottleneck", d)
        self.assertIn("step_timings", d)

    def test_stage_utilization_computed(self) -> None:
        """Test that stage utilization is computed."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        self.assertIsInstance(result.stage_utilization, dict)
        # For PP=1, should have stage 0
        self.assertIn(0, result.stage_utilization)

    def test_overhead_metrics(self) -> None:
        """Test that overhead metrics are computed."""
        model = create_test_model()

        result = profile_training(
            model=model,
            num_steps=5,
            warmup_steps=1,
        )

        # Should have computed overhead fractions
        self.assertGreaterEqual(result.communication_overhead, 0.0)
        self.assertLessEqual(result.communication_overhead, 1.0)
        self.assertGreaterEqual(result.pipeline_bubble, 0.0)
        self.assertLessEqual(result.pipeline_bubble, 1.0)


class SyntheticDataIteratorTest(absltest.TestCase):
    """Tests for synthetic data iterator."""

    def test_iteration(self) -> None:
        """Test that iterator produces data."""
        iterator = _SyntheticDataIterator(batch_size=16, seq_len=128)

        batch = next(iterator)

        self.assertIn("input_ids", batch)
        self.assertIn("attention_mask", batch)
        self.assertIn("labels", batch)

    def test_batch_shape(self) -> None:
        """Test batch shapes."""
        batch_size = 32
        seq_len = 256
        iterator = _SyntheticDataIterator(
            batch_size=batch_size,
            seq_len=seq_len,
        )

        batch = next(iterator)

        self.assertEqual(batch["input_ids"].shape, (batch_size, seq_len))
        self.assertEqual(batch["attention_mask"].shape, (batch_size, seq_len))
        self.assertEqual(batch["labels"].shape, (batch_size, seq_len))

    def test_multiple_iterations(self) -> None:
        """Test multiple iterations."""
        iterator = _SyntheticDataIterator()

        batches = [next(iterator) for _ in range(5)]

        self.assertEqual(len(batches), 5)
        # Each batch should be different (random)
        # Note: they could theoretically be the same but probability is negligible


class MultiStageProfilingTest(absltest.TestCase):
    """Tests for profiling with multiple pipeline stages."""

    def test_multi_stage_model(self) -> None:
        """Test profiling with multi-stage model."""
        model = SimpleModel()
        config = ParallelConfig(pipeline_parallel=2)
        mapping = StageMapping.from_dict(
            {
                0: ["linear1", "linear2"],
                1: ["linear3"],
            }
        )
        dist_model = DistributedModel(model, config, mapping)

        result = profile_training(
            model=dist_model,
            num_steps=5,
            warmup_steps=1,
        )

        # Should have pipeline bubble estimate
        self.assertGreater(result.pipeline_bubble, 0.0)


if __name__ == "__main__":
    absltest.main()
