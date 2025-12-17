"""Tests for results.timing module."""

from absl.testing import absltest

from distensor.results.timing import StageTiming, Timing


class StageTimingTest(absltest.TestCase):
    """Tests for StageTiming dataclass."""

    def test_default_values(self) -> None:
        """Test default values are zeros."""
        st = StageTiming()
        self.assertEqual(st.forward_ms, 0.0)
        self.assertEqual(st.backward_ms, 0.0)
        self.assertEqual(st.waiting_ms, 0.0)

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        st = StageTiming(forward_ms=10.0, backward_ms=20.0, waiting_ms=5.0)
        self.assertEqual(st.forward_ms, 10.0)
        self.assertEqual(st.backward_ms, 20.0)
        self.assertEqual(st.waiting_ms, 5.0)

    def test_total_ms(self) -> None:
        """Test total_ms property."""
        st = StageTiming(forward_ms=10.0, backward_ms=20.0, waiting_ms=5.0)
        self.assertEqual(st.total_ms, 35.0)

    def test_compute_ms(self) -> None:
        """Test compute_ms property excludes waiting."""
        st = StageTiming(forward_ms=10.0, backward_ms=20.0, waiting_ms=5.0)
        self.assertEqual(st.compute_ms, 30.0)

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        st = StageTiming(forward_ms=10.0, backward_ms=20.0, waiting_ms=5.0)
        d = st.to_dict()
        self.assertEqual(d["forward_ms"], 10.0)
        self.assertEqual(d["backward_ms"], 20.0)
        self.assertEqual(d["waiting_ms"], 5.0)
        self.assertEqual(d["total_ms"], 35.0)
        self.assertEqual(d["compute_ms"], 30.0)

    def test_frozen(self) -> None:
        """Test dataclass is frozen."""
        st = StageTiming(forward_ms=10.0)
        with self.assertRaises(AttributeError):
            st.forward_ms = 20.0  # type: ignore[misc]


class TimingTest(absltest.TestCase):
    """Tests for Timing dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        t = Timing()
        self.assertEqual(t.total_ms, 0.0)
        self.assertEqual(t.forward_ms, 0.0)
        self.assertEqual(t.backward_ms, 0.0)
        self.assertEqual(t.communication_ms, 0.0)
        self.assertEqual(t.data_loading_ms, 0.0)
        self.assertEqual(t.pipeline_bubble_ms, 0.0)
        self.assertEqual(t.stage_times, {})

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        t = Timing(
            total_ms=100.0,
            forward_ms=40.0,
            backward_ms=30.0,
            communication_ms=20.0,
            data_loading_ms=5.0,
            pipeline_bubble_ms=5.0,
        )
        self.assertEqual(t.total_ms, 100.0)
        self.assertEqual(t.forward_ms, 40.0)

    def test_with_stage_times(self) -> None:
        """Test with per-stage timing."""
        stage_times = {
            0: StageTiming(forward_ms=20.0, backward_ms=15.0),
            1: StageTiming(forward_ms=20.0, backward_ms=15.0),
        }
        t = Timing(total_ms=100.0, forward_ms=40.0, backward_ms=30.0, stage_times=stage_times)
        self.assertEqual(len(t.stage_times), 2)
        self.assertEqual(t.stage_times[0].forward_ms, 20.0)


class TimingUtilizationTest(absltest.TestCase):
    """Tests for get_utilization method."""

    def test_utilization_normal(self) -> None:
        """Test utilization calculation."""
        t = Timing(total_ms=100.0, forward_ms=40.0, backward_ms=30.0)
        self.assertAlmostEqual(t.get_utilization(), 0.7)

    def test_utilization_zero_total(self) -> None:
        """Test utilization with zero total returns zero."""
        t = Timing(total_ms=0.0)
        self.assertEqual(t.get_utilization(), 0.0)

    def test_utilization_capped_at_one(self) -> None:
        """Test utilization is capped at 1.0 if compute > total."""
        t = Timing(total_ms=50.0, forward_ms=40.0, backward_ms=30.0)
        self.assertEqual(t.get_utilization(), 1.0)


class TimingBreakdownTest(absltest.TestCase):
    """Tests for get_breakdown method."""

    def test_breakdown_normal(self) -> None:
        """Test breakdown calculation."""
        t = Timing(
            total_ms=100.0,
            forward_ms=40.0,
            backward_ms=30.0,
            communication_ms=20.0,
            data_loading_ms=5.0,
            pipeline_bubble_ms=5.0,
        )
        b = t.get_breakdown()
        self.assertAlmostEqual(b["forward"], 0.4)
        self.assertAlmostEqual(b["backward"], 0.3)
        self.assertAlmostEqual(b["communication"], 0.2)
        self.assertAlmostEqual(b["data_loading"], 0.05)
        self.assertAlmostEqual(b["pipeline_bubble"], 0.05)
        self.assertAlmostEqual(b["other"], 0.0)

    def test_breakdown_with_other(self) -> None:
        """Test breakdown includes unaccounted time as 'other'."""
        t = Timing(
            total_ms=100.0,
            forward_ms=30.0,
            backward_ms=20.0,
            communication_ms=10.0,
        )
        b = t.get_breakdown()
        self.assertAlmostEqual(b["other"], 0.4)

    def test_breakdown_zero_total(self) -> None:
        """Test breakdown with zero total returns zeros."""
        t = Timing(total_ms=0.0)
        b = t.get_breakdown()
        self.assertEqual(b["forward"], 0.0)
        self.assertEqual(b["backward"], 0.0)


class TimingToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        stage_times = {0: StageTiming(forward_ms=20.0, backward_ms=15.0)}
        t = Timing(
            total_ms=100.0,
            forward_ms=40.0,
            backward_ms=30.0,
            communication_ms=20.0,
            stage_times=stage_times,
        )
        d = t.to_dict()
        self.assertEqual(d["total_ms"], 100.0)
        self.assertEqual(d["forward_ms"], 40.0)
        self.assertIn("utilization", d)
        self.assertIn("breakdown", d)
        self.assertIn("0", d["stage_times"])
        self.assertEqual(d["stage_times"]["0"]["forward_ms"], 20.0)


class TimingFromDictTest(absltest.TestCase):
    """Tests for from_dict method."""

    def test_from_dict(self) -> None:
        """Test from_dict deserialization."""
        d = {
            "total_ms": 100.0,
            "forward_ms": 40.0,
            "backward_ms": 30.0,
            "communication_ms": 20.0,
            "data_loading_ms": 5.0,
            "pipeline_bubble_ms": 5.0,
            "stage_times": {"0": {"forward_ms": 20.0, "backward_ms": 15.0, "waiting_ms": 5.0}},
        }
        t = Timing.from_dict(d)
        self.assertEqual(t.total_ms, 100.0)
        self.assertEqual(t.forward_ms, 40.0)
        self.assertEqual(len(t.stage_times), 1)
        self.assertEqual(t.stage_times[0].forward_ms, 20.0)

    def test_from_dict_defaults(self) -> None:
        """Test from_dict with missing fields uses defaults."""
        d = {"total_ms": 50.0}
        t = Timing.from_dict(d)
        self.assertEqual(t.total_ms, 50.0)
        self.assertEqual(t.forward_ms, 0.0)
        self.assertEqual(t.stage_times, {})


class TimingRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        stage_times = {
            0: StageTiming(forward_ms=20.0, backward_ms=15.0, waiting_ms=5.0),
            1: StageTiming(forward_ms=18.0, backward_ms=12.0, waiting_ms=3.0),
        }
        original = Timing(
            total_ms=100.0,
            forward_ms=38.0,
            backward_ms=27.0,
            communication_ms=20.0,
            data_loading_ms=5.0,
            pipeline_bubble_ms=2.0,
            stage_times=stage_times,
        )
        d = original.to_dict()
        restored = Timing.from_dict(d)

        self.assertEqual(restored.total_ms, original.total_ms)
        self.assertEqual(restored.forward_ms, original.forward_ms)
        self.assertEqual(restored.backward_ms, original.backward_ms)
        self.assertEqual(restored.communication_ms, original.communication_ms)
        self.assertEqual(len(restored.stage_times), len(original.stage_times))
        self.assertEqual(restored.stage_times[0].forward_ms, original.stage_times[0].forward_ms)


if __name__ == "__main__":
    absltest.main()
