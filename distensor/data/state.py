"""Data loader state management for checkpoint/resume.

This module provides the DataLoaderState class for tracking data position
during training, enabling checkpoint/resume functionality.

Example:
    Save and restore data loader position:

    >>> from distensor.data import DataLoader, DataLoaderState
    >>> loader = DataLoader(source, global_batch_size=256, micro_batch_size=32)
    >>> # ... train for some steps ...
    >>> state = loader.state_dict()
    >>> # ... later, after loading checkpoint ...
    >>> loader.load_state_dict(state)
"""

import pickle
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DataLoaderState:
    """State of a DataLoader for checkpoint/resume.

    Tracks the exact position in the data iteration, allowing training
    to resume from where it left off without repeating or skipping data.

    Attributes:
        epoch: Current epoch number.
        batch_index: Index of the current batch within the epoch.
        file_index: Index of the current file (for file-based sources).
        sample_offset: Offset within the current file.
        rng_state: Serialized RNG state for reproducible shuffling.
        total_batches_yielded: Total batches yielded since start.
        source_state: State dict from the underlying DataSource.
    """

    epoch: int = 0
    batch_index: int = 0
    file_index: int = 0
    sample_offset: int = 0
    rng_state: bytes = field(default_factory=bytes)
    total_batches_yielded: int = 0
    source_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to a JSON-compatible dictionary.

        Returns:
            Dictionary with all state fields.
        """
        return {
            "epoch": self.epoch,
            "batch_index": self.batch_index,
            "file_index": self.file_index,
            "sample_offset": self.sample_offset,
            "rng_state": self.rng_state.hex() if self.rng_state else "",
            "total_batches_yielded": self.total_batches_yielded,
            "source_state": self.source_state,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DataLoaderState":
        """Create state from a dictionary.

        Args:
            d: Dictionary from previous to_dict() call.

        Returns:
            DataLoaderState instance.
        """
        rng_state_hex = d.get("rng_state", "")
        rng_state = bytes.fromhex(rng_state_hex) if rng_state_hex else b""

        return cls(
            epoch=d.get("epoch", 0),
            batch_index=d.get("batch_index", 0),
            file_index=d.get("file_index", 0),
            sample_offset=d.get("sample_offset", 0),
            rng_state=rng_state,
            total_batches_yielded=d.get("total_batches_yielded", 0),
            source_state=d.get("source_state", {}),
        )

    def reset(self) -> None:
        """Reset state to initial values (start of epoch 0)."""
        self.epoch = 0
        self.batch_index = 0
        self.file_index = 0
        self.sample_offset = 0
        self.rng_state = b""
        self.total_batches_yielded = 0
        self.source_state = {}

    def advance_epoch(self) -> None:
        """Advance to the next epoch, resetting batch index."""
        self.epoch += 1
        self.batch_index = 0
        self.file_index = 0
        self.sample_offset = 0


def serialize_rng_state(rng_state: Any) -> bytes:
    """Serialize random state for storage.

    Args:
        rng_state: RNG state from random.getstate() or similar.

    Returns:
        Bytes representation of the state.
    """
    return pickle.dumps(rng_state)


def deserialize_rng_state(data: bytes) -> Any:
    """Deserialize random state from storage.

    Args:
        data: Bytes from serialize_rng_state().

    Returns:
        RNG state suitable for random.setstate().
    """
    if not data:
        return None
    return pickle.loads(data)
