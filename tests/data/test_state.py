"""Tests for data loader state management."""

import random

from absl.testing import absltest

from distensor.data.state import (
    DataLoaderState,
    deserialize_rng_state,
    serialize_rng_state,
)


class DataLoaderStateTest(absltest.TestCase):
    """Tests for DataLoaderState dataclass."""

    def test_default_values(self) -> None:
        """Test default state values."""
        state = DataLoaderState()

        self.assertEqual(state.epoch, 0)
        self.assertEqual(state.batch_index, 0)
        self.assertEqual(state.file_index, 0)
        self.assertEqual(state.sample_offset, 0)
        self.assertEqual(state.rng_state, b"")
        self.assertEqual(state.total_batches_yielded, 0)
        self.assertEqual(state.source_state, {})

    def test_custom_values(self) -> None:
        """Test creating state with custom values."""
        state = DataLoaderState(
            epoch=5,
            batch_index=100,
            file_index=3,
            sample_offset=42,
            total_batches_yielded=500,
        )

        self.assertEqual(state.epoch, 5)
        self.assertEqual(state.batch_index, 100)
        self.assertEqual(state.file_index, 3)
        self.assertEqual(state.sample_offset, 42)
        self.assertEqual(state.total_batches_yielded, 500)


class DataLoaderStateToDictTest(absltest.TestCase):
    """Tests for state dict serialization."""

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        state = DataLoaderState(
            epoch=3,
            batch_index=50,
            file_index=2,
            sample_offset=10,
            rng_state=b"\x01\x02\x03",
            total_batches_yielded=150,
            source_state={"path": "/data", "pattern": "*.pt"},
        )

        d = state.to_dict()

        self.assertEqual(d["epoch"], 3)
        self.assertEqual(d["batch_index"], 50)
        self.assertEqual(d["file_index"], 2)
        self.assertEqual(d["sample_offset"], 10)
        self.assertEqual(d["rng_state"], "010203")  # hex encoded
        self.assertEqual(d["total_batches_yielded"], 150)
        self.assertEqual(d["source_state"]["path"], "/data")

    def test_to_dict_empty_rng(self) -> None:
        """Test to_dict with empty RNG state."""
        state = DataLoaderState()

        d = state.to_dict()

        self.assertEqual(d["rng_state"], "")


class DataLoaderStateFromDictTest(absltest.TestCase):
    """Tests for state dict deserialization."""

    def test_from_dict(self) -> None:
        """Test from_dict deserialization."""
        d = {
            "epoch": 3,
            "batch_index": 50,
            "file_index": 2,
            "sample_offset": 10,
            "rng_state": "010203",
            "total_batches_yielded": 150,
            "source_state": {"path": "/data"},
        }

        state = DataLoaderState.from_dict(d)

        self.assertEqual(state.epoch, 3)
        self.assertEqual(state.batch_index, 50)
        self.assertEqual(state.file_index, 2)
        self.assertEqual(state.sample_offset, 10)
        self.assertEqual(state.rng_state, b"\x01\x02\x03")
        self.assertEqual(state.total_batches_yielded, 150)
        self.assertEqual(state.source_state["path"], "/data")

    def test_from_dict_defaults(self) -> None:
        """Test from_dict with missing fields uses defaults."""
        d = {"epoch": 5}

        state = DataLoaderState.from_dict(d)

        self.assertEqual(state.epoch, 5)
        self.assertEqual(state.batch_index, 0)
        self.assertEqual(state.file_index, 0)

    def test_from_dict_empty_rng(self) -> None:
        """Test from_dict with empty RNG state."""
        d = {"rng_state": ""}

        state = DataLoaderState.from_dict(d)

        self.assertEqual(state.rng_state, b"")


class DataLoaderStateRoundtripTest(absltest.TestCase):
    """Tests for state dict roundtrip."""

    def test_roundtrip(self) -> None:
        """Test to_dict/from_dict roundtrip."""
        original = DataLoaderState(
            epoch=10,
            batch_index=200,
            file_index=5,
            sample_offset=42,
            rng_state=b"random_state_bytes",
            total_batches_yielded=1000,
            source_state={"shuffle": True, "seed": 123},
        )

        d = original.to_dict()
        restored = DataLoaderState.from_dict(d)

        self.assertEqual(restored.epoch, original.epoch)
        self.assertEqual(restored.batch_index, original.batch_index)
        self.assertEqual(restored.file_index, original.file_index)
        self.assertEqual(restored.sample_offset, original.sample_offset)
        self.assertEqual(restored.rng_state, original.rng_state)
        self.assertEqual(restored.total_batches_yielded, original.total_batches_yielded)
        self.assertEqual(restored.source_state, original.source_state)


class DataLoaderStateResetTest(absltest.TestCase):
    """Tests for state reset."""

    def test_reset(self) -> None:
        """Test reset clears all fields."""
        state = DataLoaderState(
            epoch=5,
            batch_index=100,
            file_index=3,
            sample_offset=42,
            rng_state=b"state",
            total_batches_yielded=500,
            source_state={"key": "value"},
        )

        state.reset()

        self.assertEqual(state.epoch, 0)
        self.assertEqual(state.batch_index, 0)
        self.assertEqual(state.file_index, 0)
        self.assertEqual(state.sample_offset, 0)
        self.assertEqual(state.rng_state, b"")
        self.assertEqual(state.total_batches_yielded, 0)
        self.assertEqual(state.source_state, {})


class DataLoaderStateAdvanceEpochTest(absltest.TestCase):
    """Tests for epoch advancement."""

    def test_advance_epoch(self) -> None:
        """Test advance_epoch increments epoch and resets batch index."""
        state = DataLoaderState(
            epoch=2,
            batch_index=50,
            file_index=3,
            sample_offset=10,
        )

        state.advance_epoch()

        self.assertEqual(state.epoch, 3)
        self.assertEqual(state.batch_index, 0)
        self.assertEqual(state.file_index, 0)
        self.assertEqual(state.sample_offset, 0)


class RngStateSerializationTest(absltest.TestCase):
    """Tests for RNG state serialization."""

    def test_serialize_rng_state(self) -> None:
        """Test RNG state serialization."""
        rng = random.Random(42)
        state = rng.getstate()

        serialized = serialize_rng_state(state)

        self.assertIsInstance(serialized, bytes)
        self.assertGreater(len(serialized), 0)

    def test_deserialize_rng_state(self) -> None:
        """Test RNG state deserialization."""
        rng = random.Random(42)
        original_state = rng.getstate()

        serialized = serialize_rng_state(original_state)
        restored_state = deserialize_rng_state(serialized)

        self.assertEqual(restored_state, original_state)

    def test_rng_roundtrip_produces_same_values(self) -> None:
        """Test that restored RNG produces same sequence."""
        rng1 = random.Random(42)
        # Generate some values to advance state
        for _ in range(100):
            rng1.random()

        # Save state
        state = rng1.getstate()
        serialized = serialize_rng_state(state)

        # Generate more values
        expected = [rng1.random() for _ in range(10)]

        # Restore state to new RNG
        rng2 = random.Random()
        restored_state = deserialize_rng_state(serialized)
        rng2.setstate(restored_state)

        # Should produce same sequence
        actual = [rng2.random() for _ in range(10)]

        self.assertEqual(expected, actual)

    def test_deserialize_empty_returns_none(self) -> None:
        """Test deserializing empty bytes returns None."""
        result = deserialize_rng_state(b"")
        self.assertIsNone(result)


if __name__ == "__main__":
    absltest.main()
