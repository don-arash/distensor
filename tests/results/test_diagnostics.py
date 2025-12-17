"""Tests for results.diagnostics module."""

from absl.testing import absltest

from distensor.results.diagnostics import (
    Diagnostics,
    Histogram,
    MemorySnapshot,
    TensorStats,
)


class TensorStatsCreationTest(absltest.TestCase):
    """Tests for TensorStats dataclass creation."""

    def test_default_values(self) -> None:
        """Test default values are zeros."""
        stats = TensorStats()
        self.assertEqual(stats.mean, 0.0)
        self.assertEqual(stats.std, 0.0)
        self.assertEqual(stats.min, 0.0)
        self.assertEqual(stats.max, 0.0)
        self.assertEqual(stats.num_zeros, 0)
        self.assertEqual(stats.num_nan, 0)
        self.assertEqual(stats.num_inf, 0)

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        stats = TensorStats(
            mean=0.5,
            std=0.1,
            min=-1.0,
            max=2.0,
            num_zeros=10,
            num_nan=2,
            num_inf=1,
        )
        self.assertEqual(stats.mean, 0.5)
        self.assertEqual(stats.std, 0.1)
        self.assertEqual(stats.min, -1.0)
        self.assertEqual(stats.max, 2.0)
        self.assertEqual(stats.num_zeros, 10)
        self.assertEqual(stats.num_nan, 2)
        self.assertEqual(stats.num_inf, 1)


class TensorStatsHasBadValuesTest(absltest.TestCase):
    """Tests for has_bad_values method."""

    def test_no_bad_values(self) -> None:
        """Test clean stats returns False."""
        stats = TensorStats(mean=0.5, std=0.1, min=-1.0, max=2.0)
        self.assertFalse(stats.has_bad_values())

    def test_has_nan(self) -> None:
        """Test stats with NaN returns True."""
        stats = TensorStats(num_nan=1)
        self.assertTrue(stats.has_bad_values())

    def test_has_inf(self) -> None:
        """Test stats with Inf returns True."""
        stats = TensorStats(num_inf=1)
        self.assertTrue(stats.has_bad_values())


class TensorStatsToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        stats = TensorStats(mean=0.5, std=0.1, num_nan=2)
        d = stats.to_dict()
        self.assertEqual(d["mean"], 0.5)
        self.assertEqual(d["std"], 0.1)
        self.assertEqual(d["num_nan"], 2)


class TensorStatsRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        original = TensorStats(
            mean=0.5, std=0.1, min=-1.0, max=2.0, num_zeros=10, num_nan=2, num_inf=1
        )
        d = original.to_dict()
        restored = TensorStats.from_dict(d)
        self.assertEqual(restored.mean, original.mean)
        self.assertEqual(restored.std, original.std)
        self.assertEqual(restored.num_nan, original.num_nan)


class HistogramCreationTest(absltest.TestCase):
    """Tests for Histogram dataclass creation."""

    def test_default_values(self) -> None:
        """Test default values are empty."""
        hist = Histogram()
        self.assertEqual(hist.bins, ())
        self.assertEqual(hist.counts, ())
        self.assertEqual(hist.min_val, 0.0)
        self.assertEqual(hist.max_val, 0.0)

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        hist = Histogram(
            bins=(0.0, 0.5, 1.0),
            counts=(10, 20),
            min_val=-0.1,
            max_val=1.1,
        )
        self.assertEqual(hist.bins, (0.0, 0.5, 1.0))
        self.assertEqual(hist.counts, (10, 20))
        self.assertEqual(hist.min_val, -0.1)
        self.assertEqual(hist.max_val, 1.1)

    def test_total_count(self) -> None:
        """Test total_count property."""
        hist = Histogram(counts=(10, 20, 30))
        self.assertEqual(hist.total_count, 60)


class HistogramToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        hist = Histogram(
            bins=(0.0, 0.5, 1.0),
            counts=(10, 20),
            min_val=-0.1,
            max_val=1.1,
        )
        d = hist.to_dict()
        self.assertEqual(d["bins"], [0.0, 0.5, 1.0])
        self.assertEqual(d["counts"], [10, 20])
        self.assertEqual(d["total_count"], 30)


class HistogramRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        original = Histogram(
            bins=(0.0, 0.5, 1.0, 1.5),
            counts=(10, 20, 30),
            min_val=-0.1,
            max_val=1.6,
        )
        d = original.to_dict()
        restored = Histogram.from_dict(d)
        self.assertEqual(restored.bins, original.bins)
        self.assertEqual(restored.counts, original.counts)
        self.assertEqual(restored.min_val, original.min_val)


class MemorySnapshotCreationTest(absltest.TestCase):
    """Tests for MemorySnapshot dataclass creation."""

    def test_default_values(self) -> None:
        """Test default values are zeros."""
        mem = MemorySnapshot()
        self.assertEqual(mem.allocated_bytes, 0)
        self.assertEqual(mem.reserved_bytes, 0)
        self.assertEqual(mem.peak_allocated_bytes, 0)
        self.assertEqual(mem.by_category, {})

    def test_custom_values(self) -> None:
        """Test creating with custom values."""
        mem = MemorySnapshot(
            allocated_bytes=1024 * 1024 * 1024,  # 1 GB
            reserved_bytes=2 * 1024 * 1024 * 1024,  # 2 GB
            peak_allocated_bytes=1536 * 1024 * 1024,  # 1.5 GB
            by_category={"weights": 500 * 1024 * 1024, "activations": 500 * 1024 * 1024},
        )
        self.assertEqual(mem.allocated_bytes, 1024 * 1024 * 1024)
        self.assertEqual(len(mem.by_category), 2)


class MemorySnapshotToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        mem = MemorySnapshot(
            allocated_bytes=1024 * 1024 * 1024,
            reserved_bytes=2 * 1024 * 1024 * 1024,
            by_category={"weights": 500 * 1024 * 1024},
        )
        d = mem.to_dict()
        self.assertEqual(d["allocated_bytes"], 1024 * 1024 * 1024)
        self.assertIn("allocated_gb", d)
        self.assertAlmostEqual(d["allocated_gb"], 1.0)


class MemorySnapshotRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        original = MemorySnapshot(
            allocated_bytes=1024 * 1024 * 1024,
            reserved_bytes=2 * 1024 * 1024 * 1024,
            peak_allocated_bytes=1536 * 1024 * 1024,
            by_category={"weights": 500 * 1024 * 1024, "activations": 500 * 1024 * 1024},
        )
        d = original.to_dict()
        restored = MemorySnapshot.from_dict(d)
        self.assertEqual(restored.allocated_bytes, original.allocated_bytes)
        self.assertEqual(restored.by_category, original.by_category)


class DiagnosticsCreationTest(absltest.TestCase):
    """Tests for Diagnostics dataclass creation."""

    def test_default_values(self) -> None:
        """Test default values are empty."""
        diag = Diagnostics()
        self.assertEqual(diag.gradient_histograms, {})
        self.assertEqual(diag.gradient_stats, {})
        self.assertEqual(diag.activation_stats, {})
        self.assertEqual(diag.weight_stats, {})
        self.assertIsNone(diag.memory_snapshot)

    def test_with_stats(self) -> None:
        """Test creating with statistics."""
        grad_stats = {"layer1.weight": TensorStats(mean=0.01, std=0.001)}
        act_stats = {"layer1": TensorStats(mean=0.5, std=0.1)}
        weight_stats = {"layer1.weight": TensorStats(mean=0.0, std=0.02)}
        mem = MemorySnapshot(allocated_bytes=1024 * 1024 * 1024)

        diag = Diagnostics(
            gradient_stats=grad_stats,
            activation_stats=act_stats,
            weight_stats=weight_stats,
            memory_snapshot=mem,
        )
        self.assertEqual(len(diag.gradient_stats), 1)
        self.assertEqual(diag.gradient_stats["layer1.weight"].mean, 0.01)


class DiagnosticsSummaryTest(absltest.TestCase):
    """Tests for summary method."""

    def test_summary_empty(self) -> None:
        """Test summary with empty diagnostics."""
        diag = Diagnostics()
        summary = diag.summary()
        self.assertIn("Diagnostics Summary", summary)

    def test_summary_with_gradients(self) -> None:
        """Test summary includes gradient info."""
        diag = Diagnostics(
            gradient_stats={
                "layer1.weight": TensorStats(mean=0.01, max=0.1),
                "layer2.weight": TensorStats(mean=0.02, max=0.2),
            }
        )
        summary = diag.summary()
        self.assertIn("Gradients (2 layers)", summary)
        self.assertIn("All gradients OK", summary)

    def test_summary_with_bad_gradients(self) -> None:
        """Test summary warns about bad gradients."""
        diag = Diagnostics(
            gradient_stats={
                "layer1.weight": TensorStats(mean=0.01, num_nan=5),
            }
        )
        summary = diag.summary()
        self.assertIn("WARNING", summary)
        self.assertIn("Bad values", summary)

    def test_summary_with_memory(self) -> None:
        """Test summary includes memory info."""
        diag = Diagnostics(
            memory_snapshot=MemorySnapshot(
                allocated_bytes=2 * 1024**3,
                peak_allocated_bytes=3 * 1024**3,
            )
        )
        summary = diag.summary()
        self.assertIn("Memory", summary)
        self.assertIn("2.00 GB", summary)


class DiagnosticsToDictTest(absltest.TestCase):
    """Tests for to_dict method."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        diag = Diagnostics(
            gradient_stats={"layer1.weight": TensorStats(mean=0.01)},
            gradient_histograms={"layer1.weight": Histogram(bins=(0.0, 1.0), counts=(10,))},
            memory_snapshot=MemorySnapshot(allocated_bytes=1024),
        )
        d = diag.to_dict()
        self.assertIn("gradient_stats", d)
        self.assertIn("gradient_histograms", d)
        self.assertIn("memory_snapshot", d)
        self.assertEqual(d["gradient_stats"]["layer1.weight"]["mean"], 0.01)

    def test_to_dict_no_memory(self) -> None:
        """Test to_dict with no memory snapshot."""
        diag = Diagnostics()
        d = diag.to_dict()
        self.assertIsNone(d["memory_snapshot"])


class DiagnosticsRoundtripTest(absltest.TestCase):
    """Tests for to_dict/from_dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test roundtrip preserves data."""
        original = Diagnostics(
            gradient_stats={"layer1.weight": TensorStats(mean=0.01, std=0.001, num_nan=2)},
            gradient_histograms={"layer1.weight": Histogram(bins=(0.0, 0.5, 1.0), counts=(10, 20))},
            activation_stats={"layer1": TensorStats(mean=0.5, std=0.1)},
            weight_stats={"layer1.weight": TensorStats(mean=0.0, std=0.02)},
            memory_snapshot=MemorySnapshot(
                allocated_bytes=1024 * 1024 * 1024,
                by_category={"weights": 500 * 1024 * 1024},
            ),
        )
        d = original.to_dict()
        restored = Diagnostics.from_dict(d)

        self.assertEqual(
            restored.gradient_stats["layer1.weight"].mean,
            original.gradient_stats["layer1.weight"].mean,
        )
        self.assertEqual(
            restored.gradient_histograms["layer1.weight"].counts,
            original.gradient_histograms["layer1.weight"].counts,
        )
        self.assertEqual(
            restored.memory_snapshot.allocated_bytes,
            original.memory_snapshot.allocated_bytes,
        )

    def test_roundtrip_no_memory(self) -> None:
        """Test roundtrip with no memory snapshot."""
        original = Diagnostics(
            gradient_stats={"layer1.weight": TensorStats(mean=0.01)},
        )
        d = original.to_dict()
        restored = Diagnostics.from_dict(d)
        self.assertIsNone(restored.memory_snapshot)


if __name__ == "__main__":
    absltest.main()
