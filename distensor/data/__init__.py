"""Data pipeline module for disTensor distributed training.

This module provides data loading infrastructure that runs on the user's process
and streams batches to distributed workers. Key components:

- **DataLoader**: Main data loading class with prefetching and streaming
- **FileSource**: Data source for local filesystem files
- **PrefetchQueue**: Async prefetching for I/O hiding
- **BatchSplitter**: Batch splitting for DP and micro-batches
- **StreamManager**: gRPC streaming to Stage 0 workers
- **DataLoaderState**: Checkpoint/resume state tracking

Example:
    Basic usage with FileSource:

    >>> import distensor as ds
    >>> source = ds.data.FileSource("/path/to/data", pattern="*.pt")
    >>> loader = ds.data.DataLoader(
    ...     source=source,
    ...     global_batch_size=256,
    ...     micro_batch_size=32,
    ...     dp_degree=4,
    ... )
    >>> for batch in loader:
    ...     result = model.forward_backward(batch)
    ...     optimizer.step()

    With checkpoint/resume:

    >>> # Save state
    >>> state = loader.state_dict()
    >>> # Later, restore state
    >>> loader.load_state_dict(state)
"""

from distensor.data.batching import (
    BatchSplitter,
    collate_samples,
    get_batch_size,
    merge_batches,
)
from distensor.data.loader import DataLoader, create_data_loader
from distensor.data.prefetch import PrefetchQueue
from distensor.data.sources import DataSource, FileSource, SyntheticSource
from distensor.data.state import (
    DataLoaderState,
    deserialize_rng_state,
    serialize_rng_state,
)
from distensor.data.streaming import (
    LocalStreamManager,
    StreamManager,
    StreamResult,
    StreamStats,
    deserialize_batch,
    deserialize_tensor,
    deserialize_tensor_dict,
    serialize_batch,
    serialize_tensor,
    serialize_tensor_dict,
)

__all__ = [
    "BatchSplitter",
    "DataLoader",
    "DataLoaderState",
    "DataSource",
    "FileSource",
    "LocalStreamManager",
    "PrefetchQueue",
    "StreamManager",
    "StreamResult",
    "StreamStats",
    "SyntheticSource",
    "collate_samples",
    "create_data_loader",
    "deserialize_batch",
    "deserialize_rng_state",
    "deserialize_tensor",
    "deserialize_tensor_dict",
    "get_batch_size",
    "merge_batches",
    "serialize_batch",
    "serialize_rng_state",
    "serialize_tensor",
    "serialize_tensor_dict",
]
