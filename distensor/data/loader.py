"""DataLoader for distributed training.

This module provides the main DataLoader class that coordinates data sources,
prefetching, batching, and streaming to workers.

Example:
    Basic usage with FileSource:

    >>> from distensor.data import DataLoader, FileSource
    >>> source = FileSource("/path/to/data", pattern="*.pt")
    >>> loader = DataLoader(
    ...     source=source,
    ...     global_batch_size=256,
    ...     micro_batch_size=32,
    ... )
    >>> for step, batch in enumerate(loader):
    ...     result = model.forward_backward(batch)
    ...     optimizer.step()
"""

import random
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.exceptions import ConfigurationError, DataError
from distensor.data.batching import BatchSplitter, collate_samples
from distensor.data.prefetch import PrefetchQueue
from distensor.data.state import (
    DataLoaderState,
    deserialize_rng_state,
    serialize_rng_state,
)

if TYPE_CHECKING:
    from distensor.data.sources import DataSource
    from distensor.data.streaming import StreamManager


class DataLoader:
    """Data loader for distributed training.

    Coordinates data source iteration, prefetching, batching, and optionally
    streaming to distributed workers. Supports checkpoint/resume functionality.

    The DataLoader yields global batches suitable for distributed training.
    Batch splitting for DP replicas and micro-batches happens in `forward_backward`.

    Args:
        source: DataSource providing samples.
        global_batch_size: Total samples per optimization step.
        micro_batch_size: Samples per forward pass (for gradient accumulation).
        dp_degree: Number of data-parallel replicas (default 1).
        prefetch_batches: Number of batches to prefetch (0 disables prefetching).
        num_workers: Number of background I/O workers.
        shuffle: Whether to shuffle data order.
        seed: Random seed for reproducible shuffling.
        drop_last: Whether to drop the last incomplete batch.
        pin_memory: Whether to pin batch tensors to CPU memory.
        stream_manager: Optional StreamManager for streaming to workers.

    Attributes:
        gradient_accum_steps: Computed gradient accumulation steps.
        samples_per_dp: Samples per DP replica per step.

    Example:
        >>> loader = DataLoader(
        ...     source=source,
        ...     global_batch_size=256,
        ...     micro_batch_size=32,
        ...     dp_degree=4,
        ...     prefetch_batches=4,
        ... )
        >>> # gradient_accum_steps = 256 / (32 * 4) = 2
        >>> for batch in loader:
        ...     process(batch)  # batch has 256 samples
    """

    def __init__(
        self,
        source: "DataSource",
        global_batch_size: int,
        micro_batch_size: int,
        dp_degree: int = 1,
        prefetch_batches: int = 4,
        num_workers: int = 2,
        shuffle: bool = True,
        seed: int | None = None,
        drop_last: bool = True,
        pin_memory: bool = False,
        stream_manager: "StreamManager | None" = None,
    ) -> None:
        # Validate configuration
        self._validate_config(
            global_batch_size,
            micro_batch_size,
            dp_degree,
        )

        self._source = source
        self._global_batch_size = global_batch_size
        self._micro_batch_size = micro_batch_size
        self._dp_degree = dp_degree
        self._prefetch_batches = prefetch_batches
        self._num_workers = num_workers
        self._shuffle = shuffle
        self._seed = seed
        self._drop_last = drop_last
        self._pin_memory = pin_memory
        self._stream_manager = stream_manager

        # Computed values
        self._samples_per_dp = global_batch_size // dp_degree
        self._gradient_accum_steps = self._samples_per_dp // micro_batch_size

        # State tracking
        self._state = DataLoaderState()
        self._rng = random.Random(seed)
        self._prefetch_queue: PrefetchQueue | None = None
        self._splitter = BatchSplitter()

    def _validate_config(
        self,
        global_batch_size: int,
        micro_batch_size: int,
        dp_degree: int,
    ) -> None:
        """Validate configuration parameters."""
        if global_batch_size <= 0:
            raise ConfigurationError(
                f"global_batch_size must be positive, got {global_batch_size}",
                {"global_batch_size": global_batch_size},
            )

        if micro_batch_size <= 0:
            raise ConfigurationError(
                f"micro_batch_size must be positive, got {micro_batch_size}",
                {"micro_batch_size": micro_batch_size},
            )

        if dp_degree <= 0:
            raise ConfigurationError(
                f"dp_degree must be positive, got {dp_degree}",
                {"dp_degree": dp_degree},
            )

        if global_batch_size % dp_degree != 0:
            raise ConfigurationError(
                f"global_batch_size ({global_batch_size}) must be divisible by dp_degree ({dp_degree})",
                {"global_batch_size": global_batch_size, "dp_degree": dp_degree},
            )

        samples_per_dp = global_batch_size // dp_degree
        if samples_per_dp % micro_batch_size != 0:
            raise ConfigurationError(
                f"samples_per_dp ({samples_per_dp}) must be divisible by micro_batch_size ({micro_batch_size})",
                {"samples_per_dp": samples_per_dp, "micro_batch_size": micro_batch_size},
            )

    @property
    def global_batch_size(self) -> int:
        """Return the global batch size."""
        return self._global_batch_size

    @property
    def micro_batch_size(self) -> int:
        """Return the micro-batch size."""
        return self._micro_batch_size

    @property
    def dp_degree(self) -> int:
        """Return the data-parallel degree."""
        return self._dp_degree

    @property
    def gradient_accum_steps(self) -> int:
        """Return the number of gradient accumulation steps."""
        return self._gradient_accum_steps

    @property
    def samples_per_dp(self) -> int:
        """Return samples per DP replica per optimization step."""
        return self._samples_per_dp

    @property
    def epoch(self) -> int:
        """Return the current epoch number."""
        return self._state.epoch

    def __len__(self) -> int:
        """Return the number of batches per epoch.

        Returns:
            Number of batches, or -1 if source length is unknown.
        """
        source_len = len(self._source)
        if source_len < 0:
            return -1

        num_batches = source_len // self._global_batch_size
        if not self._drop_last and source_len % self._global_batch_size != 0:
            num_batches += 1

        return num_batches

    def __iter__(self) -> "DataLoaderIterator":
        """Return an iterator over batches.

        Returns:
            DataLoaderIterator yielding batch dicts.
        """
        return DataLoaderIterator(self)

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch (affects shuffling).

        Args:
            epoch: Epoch number.
        """
        self._state.epoch = epoch
        self._state.batch_index = 0

        # Update source epoch if supported
        if hasattr(self._source, "set_epoch"):
            self._source.set_epoch(epoch)

        # Reset RNG for reproducible shuffling
        if self._seed is not None:
            self._rng = random.Random(self._seed + epoch)

    def state_dict(self) -> dict[str, Any]:
        """Serialize loader state for checkpointing.

        Returns:
            State dict with position and configuration.
        """
        # Capture RNG state
        rng_state = serialize_rng_state(self._rng.getstate())

        return {
            "state": self._state.to_dict(),
            "rng_state": rng_state.hex(),
            "source_state": self._source.state_dict(),
            "config": {
                "global_batch_size": self._global_batch_size,
                "micro_batch_size": self._micro_batch_size,
                "dp_degree": self._dp_degree,
                "shuffle": self._shuffle,
                "seed": self._seed,
                "drop_last": self._drop_last,
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore loader state from checkpoint.

        Args:
            state_dict: State dict from previous state_dict() call.

        Raises:
            DataError: If state dict is incompatible.
        """
        # Restore state
        state_data = state_dict.get("state", {})
        self._state = DataLoaderState.from_dict(state_data)

        # Restore RNG state
        rng_state_hex = state_dict.get("rng_state", "")
        if rng_state_hex:
            rng_state = deserialize_rng_state(bytes.fromhex(rng_state_hex))
            if rng_state:
                self._rng.setstate(rng_state)

        # Restore source state
        source_state = state_dict.get("source_state", {})
        if source_state:
            self._source.load_state_dict(source_state)

        # Validate config compatibility
        config = state_dict.get("config", {})
        if config:
            saved_gbs = config.get("global_batch_size")
            if saved_gbs and saved_gbs != self._global_batch_size:
                raise DataError(
                    f"global_batch_size mismatch: checkpoint has {saved_gbs}, loader has {self._global_batch_size}",
                    {"checkpoint": saved_gbs, "loader": self._global_batch_size},
                )


class DataLoaderIterator:
    """Iterator for DataLoader."""

    def __init__(self, loader: DataLoader) -> None:
        self._loader = loader
        self._source_iter = iter(loader._source)
        self._sample_buffer: list[dict[str, torch.Tensor]] = []
        self._batch_index = loader._state.batch_index
        self._exhausted = False

        # Start prefetching if configured
        if loader._prefetch_batches > 0:
            self._prefetch = PrefetchQueue(
                loader._source,
                batch_size=loader._global_batch_size,
                max_batches=loader._prefetch_batches,
                num_workers=loader._num_workers,
                pin_memory=loader._pin_memory,
            )
            self._prefetch.start()
            self._use_prefetch = True
        else:
            self._prefetch = None
            self._use_prefetch = False

    def __iter__(self) -> "DataLoaderIterator":
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        """Return the next batch.

        Returns:
            Batch dict with tensors of shape [global_batch_size, ...].

        Raises:
            StopIteration: When all data has been consumed.
        """
        if self._exhausted:
            raise StopIteration

        try:
            batch = self._get_prefetched_batch() if self._use_prefetch else self._get_batch()

            # Update state
            self._batch_index += 1
            self._loader._state.batch_index = self._batch_index
            self._loader._state.total_batches_yielded += 1

            return batch

        except StopIteration:
            self._exhausted = True
            self._cleanup()
            raise

    def _get_prefetched_batch(self) -> dict[str, torch.Tensor]:
        """Get batch from prefetch queue."""
        assert self._prefetch is not None
        return self._prefetch.get()

    def _get_batch(self) -> dict[str, torch.Tensor]:
        """Get batch by collecting samples."""
        batch_size = self._loader._global_batch_size

        # Collect samples
        while len(self._sample_buffer) < batch_size:
            try:
                sample = next(self._source_iter)
                self._sample_buffer.append(sample)
            except StopIteration:
                break

        if len(self._sample_buffer) < batch_size:
            if self._loader._drop_last or not self._sample_buffer:
                raise StopIteration
            # Return partial batch
            samples = self._sample_buffer
            self._sample_buffer = []
        else:
            samples = self._sample_buffer[:batch_size]
            self._sample_buffer = self._sample_buffer[batch_size:]

        return collate_samples(samples)

    def _cleanup(self) -> None:
        """Clean up resources."""
        if self._prefetch is not None:
            self._prefetch.stop()
            self._prefetch = None

    def __del__(self) -> None:
        """Ensure cleanup on garbage collection."""
        self._cleanup()


def create_data_loader(
    source: "DataSource",
    global_batch_size: int,
    micro_batch_size: int,
    dp_degree: int = 1,
    **kwargs: Any,
) -> DataLoader:
    """Factory function for creating a DataLoader.

    Args:
        source: DataSource providing samples.
        global_batch_size: Total samples per optimization step.
        micro_batch_size: Samples per forward pass.
        dp_degree: Number of data-parallel replicas.
        **kwargs: Additional arguments passed to DataLoader.

    Returns:
        Configured DataLoader instance.

    Example:
        >>> loader = create_data_loader(
        ...     source=FileSource("/data"),
        ...     global_batch_size=256,
        ...     micro_batch_size=32,
        ...     dp_degree=4,
        ...     shuffle=True,
        ... )
    """
    return DataLoader(
        source=source,
        global_batch_size=global_batch_size,
        micro_batch_size=micro_batch_size,
        dp_degree=dp_degree,
        **kwargs,
    )
