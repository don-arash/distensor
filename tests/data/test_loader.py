"""Tests for DataLoader."""

import tempfile
from pathlib import Path
from typing import Any

import torch
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError, DataError
from distensor.data.loader import DataLoader, create_data_loader
from distensor.data.sources import DataSource, DataSourceIterator, FileSource


class MockDataSource(DataSource):
    """Mock data source for testing."""

    def __init__(self, num_samples: int = 100, sample_dim: int = 10) -> None:
        self._num_samples = num_samples
        self._sample_dim = sample_dim
        self._epoch = 0
        self._position = 0

    def __iter__(self) -> "MockDataSourceIterator":
        return MockDataSourceIterator(self)

    def __len__(self) -> int:
        return self._num_samples

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self._position = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "position": self._position,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._epoch = state.get("epoch", 0)
        self._position = state.get("position", 0)


class MockDataSourceIterator(DataSourceIterator):
    """Iterator for MockDataSource."""

    def __init__(self, source: MockDataSource) -> None:
        self._source = source
        self._index = 0

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._index >= self._source._num_samples:
            raise StopIteration

        sample = {
            "x": torch.randn(self._source._sample_dim),
            "idx": torch.tensor([self._index]),
        }
        self._index += 1
        self._source._position = self._index
        return sample


class DataLoaderCreationTest(absltest.TestCase):
    """Tests for DataLoader creation."""

    def test_create_basic(self) -> None:
        """Test basic creation."""
        source = MockDataSource(num_samples=100)
        loader = DataLoader(
            source=source,
            global_batch_size=32,
            micro_batch_size=8,
        )

        self.assertEqual(loader.global_batch_size, 32)
        self.assertEqual(loader.micro_batch_size, 8)
        self.assertEqual(loader.dp_degree, 1)
        self.assertEqual(loader.gradient_accum_steps, 4)  # 32 / (8 * 1)
        self.assertEqual(loader.samples_per_dp, 32)

    def test_create_with_dp(self) -> None:
        """Test creation with data parallelism."""
        source = MockDataSource()
        loader = DataLoader(
            source=source,
            global_batch_size=64,
            micro_batch_size=8,
            dp_degree=4,
        )

        self.assertEqual(loader.dp_degree, 4)
        self.assertEqual(loader.samples_per_dp, 16)  # 64 / 4
        self.assertEqual(loader.gradient_accum_steps, 2)  # 16 / 8

    def test_invalid_global_batch_size_raises(self) -> None:
        """Test that invalid global_batch_size raises error."""
        source = MockDataSource()

        with self.assertRaises(ConfigurationError):
            DataLoader(source, global_batch_size=0, micro_batch_size=8)

        with self.assertRaises(ConfigurationError):
            DataLoader(source, global_batch_size=-1, micro_batch_size=8)

    def test_invalid_micro_batch_size_raises(self) -> None:
        """Test that invalid micro_batch_size raises error."""
        source = MockDataSource()

        with self.assertRaises(ConfigurationError):
            DataLoader(source, global_batch_size=32, micro_batch_size=0)

    def test_invalid_dp_degree_raises(self) -> None:
        """Test that invalid dp_degree raises error."""
        source = MockDataSource()

        with self.assertRaises(ConfigurationError):
            DataLoader(source, global_batch_size=32, micro_batch_size=8, dp_degree=0)

    def test_indivisible_global_by_dp_raises(self) -> None:
        """Test that global_batch_size not divisible by dp_degree raises error."""
        source = MockDataSource()

        with self.assertRaises(ConfigurationError) as cm:
            DataLoader(
                source,
                global_batch_size=30,  # Not divisible by 4
                micro_batch_size=8,
                dp_degree=4,
            )
        self.assertIn("divisible", str(cm.exception))

    def test_indivisible_dp_by_micro_raises(self) -> None:
        """Test that samples_per_dp not divisible by micro_batch_size raises error."""
        source = MockDataSource()

        with self.assertRaises(ConfigurationError) as cm:
            DataLoader(
                source,
                global_batch_size=32,
                micro_batch_size=5,  # 32 not divisible by 5
                dp_degree=1,
            )
        self.assertIn("divisible", str(cm.exception))


class DataLoaderIterationTest(absltest.TestCase):
    """Tests for DataLoader iteration."""

    def test_iterate_basic(self) -> None:
        """Test basic iteration."""
        source = MockDataSource(num_samples=64)
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            prefetch_batches=0,  # Disable prefetch for deterministic testing
        )

        batches = list(loader)

        self.assertEqual(len(batches), 4)  # 64 / 16
        for batch in batches:
            self.assertIn("x", batch)
            self.assertIn("idx", batch)
            self.assertEqual(batch["x"].shape[0], 16)

    def test_iterate_drops_last(self) -> None:
        """Test that incomplete last batch is dropped by default."""
        source = MockDataSource(num_samples=50)  # 50 / 16 = 3.125
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            drop_last=True,
            prefetch_batches=0,
        )

        batches = list(loader)
        self.assertEqual(len(batches), 3)  # Last 2 samples dropped

    def test_iterate_keeps_last(self) -> None:
        """Test that incomplete last batch is kept when drop_last=False."""
        source = MockDataSource(num_samples=50)
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            drop_last=False,
            prefetch_batches=0,
        )

        batches = list(loader)
        self.assertEqual(len(batches), 4)  # Including partial batch
        self.assertEqual(batches[-1]["x"].shape[0], 2)  # Last batch has 2 samples

    def test_length(self) -> None:
        """Test __len__ returns correct batch count."""
        source = MockDataSource(num_samples=100)
        loader = DataLoader(
            source=source,
            global_batch_size=32,
            micro_batch_size=8,
            drop_last=True,
        )

        self.assertEqual(len(loader), 3)  # 100 / 32 = 3.125, drops last

    def test_length_without_drop(self) -> None:
        """Test __len__ with drop_last=False."""
        source = MockDataSource(num_samples=100)
        loader = DataLoader(
            source=source,
            global_batch_size=32,
            micro_batch_size=8,
            drop_last=False,
        )

        self.assertEqual(len(loader), 4)  # Includes partial batch


class DataLoaderEpochTest(absltest.TestCase):
    """Tests for epoch management."""

    def test_epoch_property(self) -> None:
        """Test epoch property."""
        source = MockDataSource()
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
        )

        self.assertEqual(loader.epoch, 0)

    def test_set_epoch(self) -> None:
        """Test set_epoch method."""
        source = MockDataSource()
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
        )

        loader.set_epoch(5)
        self.assertEqual(loader.epoch, 5)


class DataLoaderStateDictTest(absltest.TestCase):
    """Tests for state dict save/load."""

    def test_state_dict(self) -> None:
        """Test state_dict method."""
        source = MockDataSource()
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            shuffle=True,
            seed=42,
        )

        # Iterate some batches
        for i, _batch in enumerate(loader):
            if i >= 2:
                break

        state = loader.state_dict()

        self.assertIn("state", state)
        self.assertIn("source_state", state)
        self.assertIn("config", state)
        self.assertEqual(state["config"]["global_batch_size"], 16)

    def test_load_state_dict(self) -> None:
        """Test load_state_dict method."""
        source = MockDataSource()
        loader1 = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            prefetch_batches=0,
        )

        # Set some state
        loader1.set_epoch(3)

        state = loader1.state_dict()

        # Create new loader and restore state
        source2 = MockDataSource()
        loader2 = DataLoader(
            source=source2,
            global_batch_size=16,
            micro_batch_size=8,
        )

        loader2.load_state_dict(state)

        self.assertEqual(loader2.epoch, 3)

    def test_load_state_dict_mismatch_raises(self) -> None:
        """Test that loading state with mismatched config raises error."""
        source = MockDataSource()
        loader1 = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
        )
        state = loader1.state_dict()

        loader2 = DataLoader(
            source=MockDataSource(),
            global_batch_size=32,  # Different!
            micro_batch_size=8,
        )

        with self.assertRaises(DataError) as cm:
            loader2.load_state_dict(state)
        self.assertIn("mismatch", str(cm.exception).lower())


class DataLoaderWithPrefetchTest(absltest.TestCase):
    """Tests for DataLoader with prefetching."""

    def test_iterate_with_prefetch(self) -> None:
        """Test iteration with prefetching enabled."""
        source = MockDataSource(num_samples=64)
        loader = DataLoader(
            source=source,
            global_batch_size=16,
            micro_batch_size=8,
            prefetch_batches=4,
            num_workers=1,  # Single worker for deterministic testing
        )

        batches = list(loader)

        self.assertEqual(len(batches), 4)
        for batch in batches:
            self.assertEqual(batch["x"].shape[0], 16)


class DataLoaderWithFileSourceTest(absltest.TestCase):
    """Tests for DataLoader with FileSource."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_with_file_source(self) -> None:
        """Test DataLoader with actual FileSource."""
        # Create test files
        for i in range(3):
            data = {
                "input_ids": torch.randint(0, 100, (10, 32)),
                "labels": torch.randint(0, 10, (10,)),
            }
            torch.save(data, self.temp_path / f"data_{i}.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")
        loader = DataLoader(
            source=source,
            global_batch_size=10,
            micro_batch_size=5,
            prefetch_batches=0,
        )

        batches = list(loader)

        self.assertEqual(len(batches), 3)  # 30 samples / 10 batch_size
        for batch in batches:
            self.assertEqual(batch["input_ids"].shape, (10, 32))


class CreateDataLoaderTest(absltest.TestCase):
    """Tests for create_data_loader factory function."""

    def test_create_data_loader(self) -> None:
        """Test factory function."""
        source = MockDataSource()
        loader = create_data_loader(
            source=source,
            global_batch_size=32,
            micro_batch_size=8,
            dp_degree=2,
            shuffle=True,
        )

        self.assertIsInstance(loader, DataLoader)
        self.assertEqual(loader.global_batch_size, 32)
        self.assertEqual(loader.dp_degree, 2)


if __name__ == "__main__":
    absltest.main()
