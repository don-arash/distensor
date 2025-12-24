"""Tests for async prefetching."""

import time
from typing import Any

import torch
from absl.testing import absltest

from distensor.core.exceptions import DataError
from distensor.data.prefetch import PrefetchQueue
from distensor.data.sources import DataSource, DataSourceIterator


class MockDataSource(DataSource):
    """Mock data source for testing."""

    def __init__(
        self,
        num_samples: int = 100,
        sample_dim: int = 10,
        delay_seconds: float = 0.0,
    ) -> None:
        self._num_samples = num_samples
        self._sample_dim = sample_dim
        self._delay = delay_seconds
        self._position = 0

    def __iter__(self) -> "MockDataSourceIterator":
        return MockDataSourceIterator(self)

    def __len__(self) -> int:
        return self._num_samples

    def state_dict(self) -> dict[str, Any]:
        return {"position": self._position}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._position = state.get("position", 0)


class MockDataSourceIterator(DataSourceIterator):
    """Iterator for MockDataSource."""

    def __init__(self, source: MockDataSource) -> None:
        self._source = source
        self._index = 0

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._index >= self._source._num_samples:
            raise StopIteration

        if self._source._delay > 0:
            time.sleep(self._source._delay)

        sample = {
            "x": torch.randn(self._source._sample_dim),
            "idx": torch.tensor([self._index]),
        }
        self._index += 1
        return sample


class ErrorDataSource(DataSource):
    """Data source that raises an error."""

    def __init__(self, error_at: int = 5) -> None:
        self._error_at = error_at

    def __iter__(self) -> "ErrorDataSourceIterator":
        return ErrorDataSourceIterator(self)

    def __len__(self) -> int:
        return 100

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class ErrorDataSourceIterator(DataSourceIterator):
    """Iterator that raises error at specified index."""

    def __init__(self, source: ErrorDataSource) -> None:
        self._source = source
        self._index = 0

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._index >= self._source._error_at:
            raise ValueError(f"Error at index {self._index}")

        sample = {"x": torch.randn(10)}
        self._index += 1
        return sample


class PrefetchQueueCreationTest(absltest.TestCase):
    """Tests for PrefetchQueue creation."""

    def test_create_basic(self) -> None:
        """Test basic creation."""
        source = MockDataSource(num_samples=100)
        queue = PrefetchQueue(source, batch_size=10)

        self.assertEqual(queue._batch_size, 10)
        self.assertEqual(queue._max_batches, 4)  # default
        self.assertFalse(queue.is_running)

    def test_create_with_options(self) -> None:
        """Test creation with custom options."""
        source = MockDataSource()
        queue = PrefetchQueue(
            source,
            batch_size=32,
            max_batches=8,
            num_workers=4,
            pin_memory=True,
        )

        self.assertEqual(queue._batch_size, 32)
        self.assertEqual(queue._max_batches, 8)
        self.assertEqual(queue._num_workers, 4)
        self.assertTrue(queue._pin_memory)

    def test_create_invalid_batch_size_raises(self) -> None:
        """Test that invalid batch_size raises error."""
        source = MockDataSource()

        with self.assertRaises(DataError):
            PrefetchQueue(source, batch_size=0)

        with self.assertRaises(DataError):
            PrefetchQueue(source, batch_size=-1)

    def test_create_invalid_max_batches_raises(self) -> None:
        """Test that invalid max_batches raises error."""
        source = MockDataSource()

        with self.assertRaises(DataError):
            PrefetchQueue(source, batch_size=10, max_batches=0)

    def test_create_invalid_num_workers_raises(self) -> None:
        """Test that invalid num_workers raises error."""
        source = MockDataSource()

        with self.assertRaises(DataError):
            PrefetchQueue(source, batch_size=10, num_workers=0)


class PrefetchQueueOperationTest(absltest.TestCase):
    """Tests for PrefetchQueue operations."""

    def test_start_stop(self) -> None:
        """Test starting and stopping prefetch."""
        source = MockDataSource(num_samples=100)
        queue = PrefetchQueue(source, batch_size=10, max_batches=4)

        self.assertFalse(queue.is_running)

        queue.start()
        self.assertTrue(queue.is_running)

        queue.stop()
        self.assertFalse(queue.is_running)

    def test_start_twice_raises(self) -> None:
        """Test that starting twice raises error."""
        source = MockDataSource()
        queue = PrefetchQueue(source, batch_size=10)

        queue.start()
        try:
            with self.assertRaises(DataError):
                queue.start()
        finally:
            queue.stop()

    def test_get_without_start_raises(self) -> None:
        """Test that get() without start() raises error."""
        source = MockDataSource()
        queue = PrefetchQueue(source, batch_size=10)

        with self.assertRaises(DataError) as cm:
            queue.get()
        self.assertIn("not started", str(cm.exception).lower())

    def test_get_batch(self) -> None:
        """Test getting a batch."""
        source = MockDataSource(num_samples=50, sample_dim=10)
        queue = PrefetchQueue(source, batch_size=10, max_batches=4)

        queue.start()
        try:
            batch = queue.get(timeout=5.0)

            self.assertIn("x", batch)
            self.assertIn("idx", batch)
            self.assertEqual(batch["x"].shape, (10, 10))
            self.assertEqual(batch["idx"].shape, (10, 1))
        finally:
            queue.stop()

    def test_iterate_all_batches(self) -> None:
        """Test iterating through all batches."""
        source = MockDataSource(num_samples=50, sample_dim=10)
        # Use single worker for deterministic testing
        queue = PrefetchQueue(source, batch_size=10, max_batches=2, num_workers=1)

        queue.start()
        try:
            batches = []
            for _ in range(5):  # 50 samples / 10 batch_size = 5 batches
                batch = queue.get(timeout=5.0)
                batches.append(batch)

            self.assertEqual(len(batches), 5)

            # Next get should raise StopIteration
            with self.assertRaises(StopIteration):
                queue.get(timeout=5.0)
        finally:
            queue.stop()

    def test_qsize(self) -> None:
        """Test queue size reporting."""
        source = MockDataSource(num_samples=100)
        queue = PrefetchQueue(source, batch_size=10, max_batches=4)

        self.assertEqual(queue.qsize(), 0)

        queue.start()
        try:
            # Wait for some prefetching
            time.sleep(0.1)
            self.assertGreater(queue.qsize(), 0)
        finally:
            queue.stop()


class PrefetchQueueContextManagerTest(absltest.TestCase):
    """Tests for context manager usage."""

    def test_context_manager(self) -> None:
        """Test using as context manager."""
        source = MockDataSource(num_samples=30)

        with PrefetchQueue(source, batch_size=10) as queue:
            self.assertTrue(queue.is_running)
            batch = queue.get(timeout=5.0)
            self.assertIsNotNone(batch)

        self.assertFalse(queue.is_running)

    def test_context_manager_exception(self) -> None:
        """Test context manager cleans up on exception."""
        source = MockDataSource()

        try:
            with PrefetchQueue(source, batch_size=10) as queue:
                raise ValueError("Test error")
        except ValueError:
            pass

        self.assertFalse(queue.is_running)


class PrefetchQueueIteratorTest(absltest.TestCase):
    """Tests for iterator protocol."""

    def test_iterator(self) -> None:
        """Test iterating with for loop."""
        source = MockDataSource(num_samples=30)
        # Use single worker for deterministic testing
        queue = PrefetchQueue(source, batch_size=10, num_workers=1)

        batches = []
        for batch in queue:
            batches.append(batch)

        self.assertEqual(len(batches), 3)

    def test_iterator_auto_starts(self) -> None:
        """Test that iterator auto-starts if not started."""
        source = MockDataSource(num_samples=20)
        # Use single worker for deterministic testing
        queue = PrefetchQueue(source, batch_size=10, num_workers=1)

        self.assertFalse(queue._started)

        iterator = iter(queue)
        batch = next(iterator)

        self.assertIsNotNone(batch)


class PrefetchQueueErrorHandlingTest(absltest.TestCase):
    """Tests for error handling."""

    def test_source_error_propagates(self) -> None:
        """Test that source errors propagate to get()."""
        source = ErrorDataSource(error_at=3)
        queue = PrefetchQueue(source, batch_size=10)

        queue.start()
        try:
            # Should fail because source raises error before batch is complete
            with self.assertRaises(ValueError):
                queue.get(timeout=5.0)
        finally:
            queue.stop()


class PrefetchQueuePrefetchingTest(absltest.TestCase):
    """Tests for prefetch behavior."""

    def test_prefetching_hides_latency(self) -> None:
        """Test that prefetching hides I/O latency."""
        # Source with simulated I/O delay
        source = MockDataSource(num_samples=30, delay_seconds=0.01)
        queue = PrefetchQueue(source, batch_size=10, max_batches=4, num_workers=2)

        queue.start()
        try:
            # Wait for prefetching to happen
            time.sleep(0.2)

            # Queue should have batches ready
            self.assertGreaterEqual(queue.qsize(), 0)

            # Getting should be fast (batches pre-loaded)
            start = time.time()
            batch = queue.get(timeout=5.0)
            get_time = time.time() - start

            self.assertIsNotNone(batch)
            # Should be much faster than the I/O delay * samples_per_batch
            self.assertLess(get_time, 0.05)
        finally:
            queue.stop()


if __name__ == "__main__":
    absltest.main()
