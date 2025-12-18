"""Tests for bottleneck analysis."""

from absl.testing import absltest

from distensor.profiling.bottleneck import (
    BottleneckType,
    analyze_bottleneck,
    classify_bottleneck,
)
from distensor.profiling.results import StepTiming


class BottleneckTypeTest(absltest.TestCase):
    """Tests for BottleneckType enum."""

    def test_values(self) -> None:
        """Test enum values exist."""
        self.assertEqual(BottleneckType.COMPUTE.value, "compute")
        self.assertEqual(BottleneckType.MEMORY.value, "memory")
        self.assertEqual(BottleneckType.NETWORK.value, "network")
        self.assertEqual(BottleneckType.PIPELINE.value, "pipeline")
        self.assertEqual(BottleneckType.UNKNOWN.value, "unknown")


class ClassifyBottleneckTest(absltest.TestCase):
    """Tests for classify_bottleneck function."""

    def test_memory_bound(self) -> None:
        """Test detection of memory-bound workload."""
        result = classify_bottleneck(
            communication_overhead=0.1,
            pipeline_bubble=0.1,
            memory_utilization=0.9,
            compute_utilization=0.5,
        )
        self.assertEqual(result, BottleneckType.MEMORY)

    def test_network_bound(self) -> None:
        """Test detection of network-bound workload."""
        result = classify_bottleneck(
            communication_overhead=0.4,
            pipeline_bubble=0.1,
            memory_utilization=0.5,
            compute_utilization=0.5,
        )
        self.assertEqual(result, BottleneckType.NETWORK)

    def test_pipeline_bound(self) -> None:
        """Test detection of pipeline-bound workload."""
        result = classify_bottleneck(
            communication_overhead=0.1,
            pipeline_bubble=0.3,
            memory_utilization=0.5,
            compute_utilization=0.5,
        )
        self.assertEqual(result, BottleneckType.PIPELINE)

    def test_compute_bound(self) -> None:
        """Test detection of compute-bound workload."""
        result = classify_bottleneck(
            communication_overhead=0.1,
            pipeline_bubble=0.1,
            memory_utilization=0.5,
            compute_utilization=0.8,
        )
        self.assertEqual(result, BottleneckType.COMPUTE)

    def test_unknown_when_low_utilization(self) -> None:
        """Test unknown bottleneck when all metrics are low."""
        result = classify_bottleneck(
            communication_overhead=0.1,
            pipeline_bubble=0.1,
            memory_utilization=0.3,
            compute_utilization=0.3,
        )
        self.assertEqual(result, BottleneckType.UNKNOWN)

    def test_memory_takes_priority(self) -> None:
        """Test that memory issues take priority over other bottlenecks."""
        result = classify_bottleneck(
            communication_overhead=0.5,  # Would be network bound
            pipeline_bubble=0.4,  # Would be pipeline bound
            memory_utilization=0.9,  # But memory is critical
            compute_utilization=0.9,
        )
        self.assertEqual(result, BottleneckType.MEMORY)


class AnalyzeBottleneckTest(absltest.TestCase):
    """Tests for analyze_bottleneck function."""

    def test_basic_analysis(self) -> None:
        """Test basic bottleneck analysis."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=30, backward_ms=50, communication_ms=15),
            StepTiming(step=1, total_ms=95, forward_ms=28, backward_ms=48, communication_ms=14),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 10.0},
            stage_utilization={0: 0.8},
            pipeline_bubble=0.1,
        )

        self.assertIsNotNone(analysis.bottleneck)
        self.assertIn(
            analysis.bottleneck.value, ["compute", "memory", "network", "pipeline", "unknown"]
        )
        self.assertTrue(len(analysis.details) > 0)

    def test_compute_bound_analysis(self) -> None:
        """Test analysis with compute-bound characteristics."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=40, backward_ms=55, communication_ms=5),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 20.0},  # 25% of 80GB
            stage_utilization={0: 0.9, 1: 0.88},
            pipeline_bubble=0.05,
            gpu_memory_capacity_gb=80.0,
        )

        # Should detect high utilization
        self.assertIn("utilization", analysis.details.lower())

    def test_memory_bound_analysis(self) -> None:
        """Test analysis with memory-bound characteristics."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=30, backward_ms=50, communication_ms=10),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 72.0},  # 90% of 80GB
            stage_utilization={0: 0.5},
            pipeline_bubble=0.1,
            gpu_memory_capacity_gb=80.0,
        )

        self.assertEqual(analysis.bottleneck, BottleneckType.MEMORY)
        self.assertIn("memory", analysis.details.lower())

    def test_network_bound_analysis(self) -> None:
        """Test analysis with network-bound characteristics."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=20, backward_ms=30, communication_ms=45),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.4},
            pipeline_bubble=0.05,
        )

        self.assertEqual(analysis.bottleneck, BottleneckType.NETWORK)
        self.assertIn("communication", analysis.details.lower())

    def test_pipeline_bound_analysis(self) -> None:
        """Test analysis with pipeline-bound characteristics."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=30, backward_ms=40, communication_ms=5),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.6, 1: 0.55, 2: 0.58, 3: 0.57},
            pipeline_bubble=0.35,  # High bubble
        )

        self.assertEqual(analysis.bottleneck, BottleneckType.PIPELINE)
        self.assertIn("bubble", analysis.details.lower())

    def test_metrics_computed(self) -> None:
        """Test that metrics are correctly computed."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=30, backward_ms=40, communication_ms=20),
            StepTiming(step=1, total_ms=100, forward_ms=30, backward_ms=40, communication_ms=20),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 30.0},
            stage_utilization={0: 0.7},
            pipeline_bubble=0.15,
            gpu_memory_capacity_gb=80.0,
        )

        self.assertEqual(analysis.metrics["avg_total_ms"], 100.0)
        self.assertEqual(analysis.metrics["avg_compute_ms"], 70.0)
        self.assertAlmostEqual(analysis.metrics["communication_fraction"], 0.2)
        self.assertEqual(analysis.metrics["pipeline_bubble"], 0.15)

    def test_empty_timings(self) -> None:
        """Test handling of empty timings."""
        analysis = analyze_bottleneck(
            step_timings=[],
            memory_per_worker={"w0": 10.0},
            stage_utilization={0: 0.5},
            pipeline_bubble=0.1,
        )

        self.assertEqual(analysis.metrics["avg_total_ms"], 0.0)

    def test_scores_normalized(self) -> None:
        """Test that scores are in valid range."""
        timings = [
            StepTiming(step=0, total_ms=100, forward_ms=30, backward_ms=50),
        ]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={"w0": 40.0},
            stage_utilization={0: 0.7},
            pipeline_bubble=0.2,
        )

        for score in analysis.scores.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_to_dict(self) -> None:
        """Test analysis serialization."""
        timings = [StepTiming(step=0, total_ms=100)]

        analysis = analyze_bottleneck(
            step_timings=timings,
            memory_per_worker={},
            stage_utilization={0: 0.5},
            pipeline_bubble=0.1,
        )

        d = analysis.to_dict()

        self.assertIn("bottleneck", d)
        self.assertIn("details", d)
        self.assertIn("scores", d)
        self.assertIn("metrics", d)


if __name__ == "__main__":
    absltest.main()
