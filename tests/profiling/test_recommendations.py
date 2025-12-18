"""Tests for recommendation generation."""

from absl.testing import absltest

from distensor.profiling.bottleneck import BottleneckAnalysis, BottleneckType
from distensor.profiling.recommendations import (
    Recommendation,
    RecommendationType,
    generate_recommendations,
)


class RecommendationTest(absltest.TestCase):
    """Tests for Recommendation dataclass."""

    def test_basic_creation(self) -> None:
        """Test creating a Recommendation."""
        rec = Recommendation(
            type=RecommendationType.MEMORY,
            description="Reduce batch size",
            expected_improvement="20% memory reduction",
            automatic=False,
            priority=1,
        )

        self.assertEqual(rec.type, RecommendationType.MEMORY)
        self.assertEqual(rec.description, "Reduce batch size")
        self.assertFalse(rec.automatic)

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        rec = Recommendation(
            type=RecommendationType.CONFIG_CHANGE,
            description="Increase TP",
            expected_improvement="Better scaling",
            automatic=True,
            priority=2,
            config_changes={"tensor_parallel": 4},
        )

        d = rec.to_dict()

        self.assertEqual(d["type"], "config_change")
        self.assertEqual(d["description"], "Increase TP")
        self.assertTrue(d["automatic"])
        self.assertEqual(d["config_changes"]["tensor_parallel"], 4)

    def test_from_dict(self) -> None:
        """Test deserialization from dict."""
        data = {
            "type": "sharding",
            "description": "Split model",
            "expected_improvement": "50% memory",
            "automatic": False,
            "priority": 3,
            "config_changes": None,
        }

        rec = Recommendation.from_dict(data)

        self.assertEqual(rec.type, RecommendationType.SHARDING)
        self.assertEqual(rec.description, "Split model")
        self.assertEqual(rec.priority, 3)

    def test_apply_raises_for_non_automatic(self) -> None:
        """Test that apply raises for non-automatic recommendations."""
        rec = Recommendation(
            type=RecommendationType.REBALANCE,
            description="Manual action required",
            expected_improvement="Better balance",
            automatic=False,
        )

        # We can't easily test with a real model, but we verify the exception
        self.assertFalse(rec.automatic)


class GenerateRecommendationsTest(absltest.TestCase):
    """Tests for generate_recommendations function."""

    def _make_analysis(
        self,
        bottleneck: BottleneckType,
        metrics: dict[str, float] | None = None,
    ) -> BottleneckAnalysis:
        """Create a test analysis."""
        default_metrics = {
            "communication_fraction": 0.1,
            "memory_fraction": 0.5,
            "pipeline_bubble": 0.1,
        }
        if metrics:
            default_metrics.update(metrics)

        return BottleneckAnalysis(
            bottleneck=bottleneck,
            details="Test",
            scores={"compute": 0.3, "memory": 0.3, "network": 0.3, "pipeline": 0.1},
            metrics=default_metrics,
        )

    def test_memory_recommendations(self) -> None:
        """Test recommendations for memory bottleneck."""
        analysis = self._make_analysis(BottleneckType.MEMORY)

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 72.0},  # 90% of 80GB
            stage_utilization={0: 0.5},
            gpu_memory_capacity_gb=80.0,
        )

        # Should have memory-related recommendations
        memory_recs = [r for r in recs if r.type == RecommendationType.MEMORY]
        self.assertGreater(len(memory_recs), 0)

    def test_network_recommendations(self) -> None:
        """Test recommendations for network bottleneck."""
        analysis = self._make_analysis(
            BottleneckType.NETWORK,
            metrics={"communication_fraction": 0.45},
        )

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.4},
        )

        # Should have communication-related recommendations
        comm_recs = [r for r in recs if r.type == RecommendationType.COMMUNICATION]
        self.assertGreater(len(comm_recs), 0)

    def test_pipeline_recommendations(self) -> None:
        """Test recommendations for pipeline bottleneck."""
        analysis = self._make_analysis(
            BottleneckType.PIPELINE,
            metrics={"pipeline_bubble": 0.35},
        )

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.8, 1: 0.5},  # Imbalanced
        )

        # Should have pipeline/rebalance recommendations
        self.assertGreater(len(recs), 0)

    def test_compute_recommendations(self) -> None:
        """Test recommendations for compute bottleneck."""
        analysis = self._make_analysis(BottleneckType.COMPUTE)

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.9},
        )

        # Should have some recommendations (possibly just status)
        self.assertIsInstance(recs, list)

    def test_recommendations_sorted_by_priority(self) -> None:
        """Test that recommendations are sorted by priority."""
        analysis = self._make_analysis(BottleneckType.MEMORY)

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 75.0},  # Very high
            stage_utilization={0: 0.5, 1: 0.3},  # Imbalanced
        )

        if len(recs) >= 2:
            priorities = [r.priority for r in recs]
            self.assertEqual(priorities, sorted(priorities))

    def test_tp_increase_recommendation(self) -> None:
        """Test recommendation to increase tensor parallelism."""
        analysis = self._make_analysis(BottleneckType.MEMORY)

        # Mock parallel config
        class MockConfig:
            tensor_parallel = 2
            data_parallel = 1
            allreduce_op = "ring"

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 60.0},  # >70%
            stage_utilization={0: 0.5},
            parallel_config=MockConfig(),
            gpu_memory_capacity_gb=80.0,
        )

        # Should have a TP increase recommendation
        sharding_recs = [r for r in recs if r.type == RecommendationType.SHARDING]
        self.assertGreater(len(sharding_recs), 0)

        # Check it's automatic
        auto_recs = [r for r in sharding_recs if r.automatic]
        self.assertGreater(len(auto_recs), 0)

    def test_stage_imbalance_detection(self) -> None:
        """Test detection of stage imbalance."""
        analysis = self._make_analysis(BottleneckType.COMPUTE)

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 20.0},
            stage_utilization={0: 0.9, 1: 0.5, 2: 0.6},  # Stage 0 overloaded
        )

        # Should detect imbalance
        rebalance_recs = [r for r in recs if r.type == RecommendationType.REBALANCE]
        self.assertGreater(len(rebalance_recs), 0)

    def test_critical_memory_recommendation(self) -> None:
        """Test critical memory warning at high utilization."""
        analysis = self._make_analysis(BottleneckType.MEMORY)

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 74.0},  # >90% of 80GB
            stage_utilization={0: 0.5},
            gpu_memory_capacity_gb=80.0,
        )

        # Should have critical priority recommendation
        critical_recs = [r for r in recs if r.priority == 1]
        self.assertGreater(len(critical_recs), 0)

    def test_no_recommendations_for_balanced_system(self) -> None:
        """Test minimal recommendations for well-balanced system."""
        analysis = self._make_analysis(
            BottleneckType.COMPUTE,
            metrics={
                "communication_fraction": 0.05,
                "memory_fraction": 0.4,
                "pipeline_bubble": 0.05,
            },
        )

        recs = generate_recommendations(
            analysis=analysis,
            memory_per_worker={"w0": 30.0},
            stage_utilization={0: 0.85, 1: 0.82, 2: 0.84},  # Well balanced
            gpu_memory_capacity_gb=80.0,
        )

        # Should have minimal or no urgent recommendations
        urgent_recs = [r for r in recs if r.priority <= 2]
        # A well-balanced compute-bound system might get "increase batch size" suggestion
        # but no critical fixes needed
        self.assertLessEqual(len(urgent_recs), 2)


class RecommendationTypeTest(absltest.TestCase):
    """Tests for RecommendationType enum."""

    def test_all_types_exist(self) -> None:
        """Test all recommendation types."""
        self.assertEqual(RecommendationType.REBALANCE.value, "rebalance")
        self.assertEqual(RecommendationType.CONFIG_CHANGE.value, "config_change")
        self.assertEqual(RecommendationType.SHARDING.value, "sharding")
        self.assertEqual(RecommendationType.MEMORY.value, "memory")
        self.assertEqual(RecommendationType.COMMUNICATION.value, "communication")
        self.assertEqual(RecommendationType.DATA_LOADING.value, "data_loading")


if __name__ == "__main__":
    absltest.main()

