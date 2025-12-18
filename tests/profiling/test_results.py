"""Tests for ProfileResult and StepTiming."""

from absl.testing import absltest

from distensor.profiling.recommendations import Recommendation, RecommendationType
from distensor.profiling.results import ProfileResult, StepTiming


class StepTimingTest(absltest.TestCase):
    """Tests for StepTiming dataclass."""

    def test_basic_creation(self) -> None:
        """Test creating a StepTiming."""
        timing = StepTiming(
            step=0,
            total_ms=100.0,
            forward_ms=30.0,
            backward_ms=50.0,
            communication_ms=15.0,
            data_loading_ms=5.0,
        )

        self.assertEqual(timing.step, 0)
        self.assertEqual(timing.total_ms, 100.0)
        self.assertEqual(timing.forward_ms, 30.0)

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        timing = StepTiming(step=5, total_ms=200.0, forward_ms=80.0)
        d = timing.to_dict()

        self.assertEqual(d["step"], 5)
        self.assertEqual(d["total_ms"], 200.0)
        self.assertEqual(d["forward_ms"], 80.0)
        self.assertEqual(d["backward_ms"], 0.0)

    def test_defaults(self) -> None:
        """Test default values."""
        timing = StepTiming(step=0, total_ms=100.0)

        self.assertEqual(timing.forward_ms, 0.0)
        self.assertEqual(timing.backward_ms, 0.0)
        self.assertEqual(timing.communication_ms, 0.0)
        self.assertEqual(timing.data_loading_ms, 0.0)


class ProfileResultTest(absltest.TestCase):
    """Tests for ProfileResult dataclass."""

    def test_basic_creation(self) -> None:
        """Test creating a ProfileResult."""
        result = ProfileResult(
            actual_throughput=1000.0,
            actual_time_per_step_ms=100.0,
            bottleneck="compute",
            bottleneck_details="Test details",
            num_steps=10,
        )

        self.assertEqual(result.actual_throughput, 1000.0)
        self.assertEqual(result.bottleneck, "compute")
        self.assertEqual(result.num_steps, 10)

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        result = ProfileResult(
            actual_throughput=500.0,
            actual_memory_per_worker={"worker_0": 10.0, "worker_1": 12.0},
            actual_time_per_step_ms=50.0,
            bottleneck="memory",
            bottleneck_details="High memory usage",
            stage_utilization={0: 0.8, 1: 0.7},
            communication_overhead=0.15,
            pipeline_bubble=0.1,
            warnings=["Warning 1"],
            num_steps=5,
        )

        d = result.to_dict()

        self.assertEqual(d["actual_throughput"], 500.0)
        self.assertEqual(d["bottleneck"], "memory")
        self.assertIn("worker_0", d["actual_memory_per_worker"])
        self.assertEqual(d["stage_utilization"]["0"], 0.8)

    def test_from_dict(self) -> None:
        """Test deserialization from dict."""
        data = {
            "actual_throughput": 750.0,
            "actual_memory_per_worker": {"worker_0": 8.0},
            "actual_time_per_step_ms": 75.0,
            "bottleneck": "network",
            "bottleneck_details": "High comm",
            "stage_utilization": {"0": 0.6, "1": 0.5},
            "communication_overhead": 0.35,
            "pipeline_bubble": 0.05,
            "warnings": [],
            "recommendations": [],
            "step_timings": [{"step": 0, "total_ms": 75.0}],
            "num_steps": 1,
        }

        result = ProfileResult.from_dict(data)

        self.assertEqual(result.actual_throughput, 750.0)
        self.assertEqual(result.bottleneck, "network")
        self.assertEqual(result.stage_utilization[0], 0.6)
        self.assertEqual(len(result.step_timings), 1)

    def test_summary(self) -> None:
        """Test summary generation."""
        result = ProfileResult(
            actual_throughput=1000.0,
            actual_memory_per_worker={"worker_0": 15.0},
            actual_time_per_step_ms=100.0,
            bottleneck="compute",
            bottleneck_details="High utilization",
            stage_utilization={0: 0.85},
            communication_overhead=0.1,
            pipeline_bubble=0.05,
            num_steps=10,
        )

        summary = result.summary()

        self.assertIn("Training Profile Results", summary)
        self.assertIn("1000.00 samples/sec", summary)
        self.assertIn("compute", summary)
        self.assertIn("15.00 GB", summary)

    def test_summary_with_recommendations(self) -> None:
        """Test summary with recommendations."""
        rec = Recommendation(
            type=RecommendationType.MEMORY,
            description="Reduce batch size",
            expected_improvement="20% memory reduction",
            automatic=True,
            priority=1,
        )

        result = ProfileResult(
            actual_throughput=500.0,
            bottleneck="memory",
            bottleneck_details="Near capacity",
            recommendations=[rec],
            num_steps=5,
        )

        summary = result.summary()

        self.assertIn("Recommendations:", summary)
        self.assertIn("Reduce batch size", summary)
        self.assertIn("[auto]", summary)

    def test_summary_with_warnings(self) -> None:
        """Test summary with warnings."""
        result = ProfileResult(
            actual_throughput=500.0,
            bottleneck="unknown",
            warnings=["Data exhausted early", "Low utilization"],
            num_steps=5,
        )

        summary = result.summary()

        self.assertIn("Warnings:", summary)
        self.assertIn("Data exhausted early", summary)

    def test_roundtrip_serialization(self) -> None:
        """Test that to_dict/from_dict roundtrips correctly."""
        original = ProfileResult(
            actual_throughput=1234.5,
            actual_memory_per_worker={"w0": 10.0, "w1": 11.0},
            actual_time_per_step_ms=81.0,
            bottleneck="pipeline",
            bottleneck_details="Large bubble",
            stage_utilization={0: 0.9, 1: 0.7, 2: 0.8},
            communication_overhead=0.12,
            pipeline_bubble=0.25,
            warnings=["Warn1", "Warn2"],
            step_timings=[
                StepTiming(step=0, total_ms=80.0, forward_ms=30.0),
                StepTiming(step=1, total_ms=82.0, forward_ms=31.0),
            ],
            num_steps=2,
        )

        d = original.to_dict()
        restored = ProfileResult.from_dict(d)

        self.assertEqual(restored.actual_throughput, original.actual_throughput)
        self.assertEqual(restored.bottleneck, original.bottleneck)
        self.assertEqual(len(restored.step_timings), len(original.step_timings))
        self.assertEqual(restored.step_timings[0].forward_ms, 30.0)


if __name__ == "__main__":
    absltest.main()

