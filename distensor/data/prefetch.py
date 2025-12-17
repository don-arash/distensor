"""Async prefetching for hiding I/O latency.

This module provides PrefetchQueue for background data loading, allowing
compute to overlap with I/O operations.

Example:
    Use prefetching with a data source:

    >>> from distensor.data import FileSource, PrefetchQueue
    >>> source = FileSource("/data/train")
    >>> prefetch = PrefetchQueue(source, batch_size=32, max_batches=4)
    >>> prefetch.start()
    >>> try:
    ...     while True:
    ...         batch = prefetch.get()
    ...         process(batch)
    ... except StopIteration:
    ...     pass
    ... finally:
    ...     prefetch.stop()
"""

import queue
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

from distensor.core.exceptions import DataError
from distensor.data.batching import collate_samples

if TYPE_CHECKING:
    from distensor.data.sources import DataSource


# Sentinel value to signal end of iteration
_END_SENTINEL = object()

# Sentinel for exception propagation
_EXCEPTION_SENTINEL = object()


@dataclass
class _QueueItem:
    """Item in the prefetch queue."""

    batch: dict[str, torch.Tensor] | None = None
    exception: Exception | None = None
    is_end: bool = False


class PrefetchQueue:
    """Async prefetch queue for hiding I/O latency.

    Uses a thread pool to load data ahead of consumption, allowing training
    computation to overlap with data loading I/O.

    Args:
        source: DataSource to prefetch from.
        batch_size: Number of samples per batch.
        max_batches: Maximum batches to hold in queue.
        num_workers: Number of background I/O threads.
        pin_memory: Whether to pin batch tensors to CPU memory.

    Example:
        >>> prefetch = PrefetchQueue(source, batch_size=32, max_batches=4)
        >>> prefetch.start()
        >>> batch = prefetch.get()  # Returns immediately if data is ready
        >>> prefetch.stop()
    """

    def __init__(
        self,
        source: "DataSource",
        batch_size: int,
        max_batches: int = 4,
        num_workers: int = 2,
        pin_memory: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise DataError(
                f"batch_size must be positive, got {batch_size}",
                {"batch_size": batch_size},
            )
        if max_batches <= 0:
            raise DataError(
                f"max_batches must be positive, got {max_batches}",
                {"max_batches": max_batches},
            )
        if num_workers <= 0:
            raise DataError(
                f"num_workers must be positive, got {num_workers}",
                {"num_workers": num_workers},
            )

        self._source = source
        self._batch_size = batch_size
        self._max_batches = max_batches
        self._num_workers = num_workers
        self._pin_memory = pin_memory

        self._queue: queue.Queue[_QueueItem] = queue.Queue(maxsize=max_batches)
        self._workers: list[threading.Thread] = []
        self._stop_event = threading.Event()
        self._started = False
        self._sample_buffer: list[dict[str, torch.Tensor]] = []
        self._buffer_lock = threading.Lock()
        self._source_iter: Iterator[dict[str, torch.Tensor]] | None = None
        self._source_exhausted = False
        self._source_lock = threading.Lock()
        self._end_signaled = False
        self._end_lock = threading.Lock()

    def start(self) -> None:
        """Start the prefetch workers.

        Raises:
            DataError: If already started.
        """
        if self._started:
            raise DataError("PrefetchQueue already started", {})

        self._stop_event.clear()
        self._source_iter = iter(self._source)
        self._source_exhausted = False
        self._end_signaled = False

        # Start worker threads
        for i in range(self._num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"PrefetchWorker-{i}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

        self._started = True

    def stop(self) -> None:
        """Stop the prefetch workers and clean up."""
        if not self._started:
            return

        self._stop_event.set()

        # Drain queue to unblock workers
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        # Wait for workers to finish
        for worker in self._workers:
            worker.join(timeout=5.0)

        self._workers.clear()
        self._started = False
        self._sample_buffer.clear()
        self._source_iter = None

    def get(self, timeout: float = 30.0) -> dict[str, torch.Tensor]:
        """Get the next prefetched batch.

        Args:
            timeout: Maximum seconds to wait for a batch.

        Returns:
            Next batch as a dict of tensors.

        Raises:
            StopIteration: When all data has been consumed.
            DataError: On timeout or worker error.
        """
        if not self._started:
            raise DataError("PrefetchQueue not started. Call start() first.", {})

        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            raise DataError(
                f"Prefetch timeout after {timeout}s",
                {"timeout": timeout},
            ) from None

        if item.is_end:
            raise StopIteration

        if item.exception is not None:
            raise item.exception

        return item.batch  # type: ignore[return-value]

    def qsize(self) -> int:
        """Return the current queue size."""
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        """Return whether prefetch workers are running."""
        return self._started and not self._stop_event.is_set()

    def _worker_loop(self) -> None:
        """Worker thread main loop."""
        while not self._stop_event.is_set():
            try:
                batch = self._fetch_batch()
                if batch is None:
                    # Source exhausted, signal end (only once)
                    self._signal_end()
                    break

                if self._pin_memory:
                    batch = self._pin_batch(batch)

                self._queue.put(_QueueItem(batch=batch))

            except StopIteration:
                self._signal_end()
                break
            except Exception as e:
                self._queue.put(_QueueItem(exception=e))
                break

    def _signal_end(self) -> None:
        """Signal end of iteration (only once across all workers)."""
        with self._end_lock:
            if not self._end_signaled:
                self._end_signaled = True
                self._queue.put(_QueueItem(is_end=True))

    def _fetch_batch(self) -> dict[str, torch.Tensor] | None:
        """Fetch a batch of samples from the source."""
        samples = []

        while len(samples) < self._batch_size:
            sample = self._get_next_sample()
            if sample is None:
                break
            samples.append(sample)

        if not samples:
            return None

        # Collate samples into batch
        return collate_samples(samples)

    def _get_next_sample(self) -> dict[str, torch.Tensor] | None:
        """Get the next sample from the source (thread-safe)."""
        with self._source_lock:
            if self._source_exhausted:
                return None

            if self._source_iter is None:
                return None

            try:
                return next(self._source_iter)
            except StopIteration:
                self._source_exhausted = True
                return None

    def _pin_batch(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Pin batch tensors to CPU memory for faster GPU transfer."""
        pinned = {}
        for key, tensor in batch.items():
            if tensor.is_cuda:
                pinned[key] = tensor
            else:
                pinned[key] = tensor.pin_memory()
        return pinned

    def __enter__(self) -> "PrefetchQueue":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        """Context manager exit."""
        self.stop()

    def __iter__(self) -> "PrefetchQueueIterator":
        """Return an iterator over prefetched batches."""
        if not self._started:
            self.start()
        return PrefetchQueueIterator(self)


class PrefetchQueueIterator:
    """Iterator wrapper for PrefetchQueue."""

    def __init__(self, prefetch_queue: PrefetchQueue) -> None:
        self._queue = prefetch_queue

    def __iter__(self) -> "PrefetchQueueIterator":
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        return self._queue.get()
