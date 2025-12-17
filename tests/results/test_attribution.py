"""Tests for results.attribution module."""

from absl.testing import absltest

from distensor.results.attribution import Attribution


class AttributionCreationTest(absltest.TestCase):
    """Tests for Attribution dataclass creation."""

    def test_default_values(self) -> None:
        """Test default values are empty."""
        attr = Attribution()
        self.assertEqual(attr.dp_replicas_used, ())
        self.assertEqual(attr.workers_by_stage, {})
        self.assertEqual(attr.stage_forward_times_ms, {})
        self.assertEqual(attr.stage_backward_times_ms, {})
        self.assertEqual(attr.micro_batch_workers, ())

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        attr = Attribution(
            dp_replicas_used=(0, 1, 2),
            workers_by_stage={0: ("w1", "w2"), 1: ("w3",)},
            stage_forward_times_ms={0: 50.0, 1: 60.0},
            stage_backward_times_ms={0: 40.0, 1: 50.0},
        )
        self.assertEqual(attr.dp_replicas_used, (0, 1, 2))
        self.assertEqual(attr.workers_by_stage[0], ("w1", "w2"))

    def test_frozen(self) -> None:
        """Test dataclass is frozen."""
        attr = Attribution(dp_replicas_used=(0, 1))
        with self.assertRaises(AttributeError):
            attr.dp_replicas_used = (0, 1, 2)  # type: ignore[misc]


class AttributionBottleneckTest(absltest.TestCase):
    """Tests for get_bottleneck_stage method."""

    def test_bottleneck_stage_normal(self) -> None:
        """Test finding bottleneck stage."""
        attr = Attribution(
            stage_forward_times_ms={0: 50.0, 1: 80.0, 2: 40.0},
            stage_backward_times_ms={0: 40.0, 1: 70.0, 2: 30.0},
        )
        # Stage 1 has highest total: 80 + 70 = 150
        self.assertEqual(attr.get_bottleneck_stage(), 1)

    def test_bottleneck_stage_forward_only(self) -> None:
        """Test bottleneck with forward times only."""
        attr = Attribution(
            stage_forward_times_ms={0: 50.0, 1: 80.0},
        )
        self.assertEqual(attr.get_bottleneck_stage(), 1)

    def test_bottleneck_stage_backward_only(self) -> None:
        """Test bottleneck with backward times only."""
        attr = Attribution(
            stage_backward_times_ms={0: 60.0, 1: 40.0},
        )
        self.assertEqual(attr.get_bottleneck_stage(), 0)

    def test_bottleneck_stage_empty(self) -> None:
        """Test bottleneck with no data returns None."""
        attr = Attribution()
        self.assertIsNone(attr.get_bottleneck_stage())


class AttributionAllWorkersTest(absltest.TestCase):
    """Tests for get_all_workers method."""

    def test_all_workers_from_stages(self) -> None:
        """Test getting all workers from stage mapping."""
        attr = Attribution(
            workers_by_stage={0: ("w1", "w2"), 1: ("w3", "w4")},
        )
        workers = attr.get_all_workers()
        self.assertEqual(workers, {"w1", "w2", "w3", "w4"})

    def test_all_workers_from_micro_batches(self) -> None:
        """Test getting workers from micro batch mapping."""
        attr = Attribution(
            micro_batch_workers=({0: "w1", 1: "w2"}, {0: "w3", 1: "w4"}),
        )
        workers = attr.get_all_workers()
        self.assertEqual(workers, {"w1", "w2", "w3", "w4"})

    def test_all_workers_combined(self) -> None:
        """Test getting workers from both sources."""
        attr = Attribution(
            workers_by_stage={0: ("w1",)},
            micro_batch_workers=({0: "w2"},),
        )
        workers = attr.get_all_workers()
        self.assertEqual(workers, {"w1", "w2"})

    def test_all_workers_empty(self) -> None:
        """Test empty attribution returns empty set."""
        attr = Attribution()
        self.assertEqual(attr.get_all_workers(), set())


class AttributionStageBalanceTest(absltest.TestCase):
    """Tests for get_stage_balance method."""

    def test_stage_balance_perfect(self) -> None:
        """Test perfect balance returns 1.0."""
        attr = Attribution(
            stage_forward_times_ms={0: 50.0, 1: 50.0},
            stage_backward_times_ms={0: 40.0, 1: 40.0},
        )
        self.assertAlmostEqual(attr.get_stage_balance(), 1.0)

    def test_stage_balance_imbalanced(self) -> None:
        """Test imbalanced stages."""
        attr = Attribution(
            stage_forward_times_ms={0: 50.0, 1: 100.0},
            stage_backward_times_ms={0: 50.0, 1: 100.0},
        )
        # min = 100, max = 200, balance = 0.5
        self.assertAlmostEqual(attr.get_stage_balance(), 0.5)

    def test_stage_balance_single_stage(self) -> None:
        """Test single stage returns 1.0."""
        attr = Attribution(
            stage_forward_times_ms={0: 50.0},
        )
        self.assertEqual(attr.get_stage_balance(), 1.0)

    def test_stage_balance_empty(self) -> None:
        """Test empty returns 1.0."""
        attr = Attribution()
        self.assertEqual(attr.get_stage_balance(), 1.0)


class AttributionWorkerTimesTest(absltest.TestCase):
    """Tests for get_worker_times method."""

    def test_worker_times_single_stage(self) -> None:
        """Test worker times with single-worker stages."""
        attr = Attribution(
            workers_by_stage={0: ("w1",), 1: ("w2",)},
            stage_forward_times_ms={0: 50.0, 1: 60.0},
            stage_backward_times_ms={0: 40.0, 1: 50.0},
        )
        times = attr.get_worker_times()
        self.assertAlmostEqual(times["w1"], 90.0)  # 50 + 40
        self.assertAlmostEqual(times["w2"], 110.0)  # 60 + 50

    def test_worker_times_shared_stage(self) -> None:
        """Test worker times with shared stages."""
        attr = Attribution(
            workers_by_stage={0: ("w1", "w2")},
            stage_forward_times_ms={0: 100.0},
            stage_backward_times_ms={0: 80.0},
        )
        times = attr.get_worker_times()
        # Time is split equally: 180 / 2 = 90
        self.assertAlmostEqual(times["w1"], 90.0)
        self.assertAlmostEqual(times["w2"], 90.0)

    def test_worker_times_empty(self) -> None:
        """Test empty returns empty dict."""
        attr = Attribution()
        self.assertEqual(attr.get_worker_times(), {})


class AttributionSlowestWorkerTest(absltest.TestCase):
    """Tests for get_slowest_worker method."""

    def test_slowest_worker(self) -> None:
        """Test finding slowest worker."""
        attr = Attribution(
            workers_by_stage={0: ("w1",), 1: ("w2",)},
            stage_forward_times_ms={0: 50.0, 1: 80.0},
            stage_backward_times_ms={0: 40.0, 1: 60.0},
        )
        self.assertEqual(attr.get_slowest_worker(), "w2")

    def test_slowest_worker_empty(self) -> None:
        """Test empty returns None."""
        attr = Attribution()
        self.assertIsNone(attr.get_slowest_worker())


class AttributionToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        attr = Attribution(
            dp_replicas_used=(0, 1),
            workers_by_stage={0: ("w1", "w2"), 1: ("w3",)},
            stage_forward_times_ms={0: 50.0, 1: 60.0},
            stage_backward_times_ms={0: 40.0, 1: 50.0},
        )
        d = attr.to_dict()
        self.assertEqual(d["dp_replicas_used"], [0, 1])
        self.assertEqual(d["workers_by_stage"]["0"], ["w1", "w2"])
        self.assertEqual(d["stage_forward_times_ms"]["0"], 50.0)
        self.assertIn("bottleneck_stage", d)
        self.assertIn("stage_balance", d)
        self.assertIn("all_workers", d)


class AttributionFromDictTest(absltest.TestCase):
    """Tests for from_dict method."""

    def test_from_dict(self) -> None:
        """Test from_dict deserialization."""
        d = {
            "dp_replicas_used": [0, 1, 2],
            "workers_by_stage": {"0": ["w1", "w2"], "1": ["w3"]},
            "stage_forward_times_ms": {"0": 50.0, "1": 60.0},
            "stage_backward_times_ms": {"0": 40.0, "1": 50.0},
            "micro_batch_workers": [{"0": "w1", "1": "w2"}],
        }
        attr = Attribution.from_dict(d)
        self.assertEqual(attr.dp_replicas_used, (0, 1, 2))
        self.assertEqual(attr.workers_by_stage[0], ("w1", "w2"))
        self.assertEqual(attr.stage_forward_times_ms[0], 50.0)
        self.assertEqual(len(attr.micro_batch_workers), 1)

    def test_from_dict_defaults(self) -> None:
        """Test from_dict with missing fields uses defaults."""
        d = {"dp_replicas_used": [0, 1]}
        attr = Attribution.from_dict(d)
        self.assertEqual(attr.dp_replicas_used, (0, 1))
        self.assertEqual(attr.workers_by_stage, {})


class AttributionRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        original = Attribution(
            dp_replicas_used=(0, 1, 2),
            workers_by_stage={0: ("w1", "w2"), 1: ("w3",)},
            stage_forward_times_ms={0: 50.0, 1: 60.0},
            stage_backward_times_ms={0: 40.0, 1: 50.0},
            micro_batch_workers=({0: "w1", 1: "w2"},),
        )
        d = original.to_dict()
        restored = Attribution.from_dict(d)

        self.assertEqual(restored.dp_replicas_used, original.dp_replicas_used)
        self.assertEqual(restored.workers_by_stage, original.workers_by_stage)
        self.assertEqual(restored.stage_forward_times_ms, original.stage_forward_times_ms)
        self.assertEqual(restored.stage_backward_times_ms, original.stage_backward_times_ms)


if __name__ == "__main__":
    absltest.main()
