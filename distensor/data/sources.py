"""Data source abstractions for disTensor data pipeline.

This module provides the DataSource abstract base class and FileSource
implementation for loading data from the local filesystem.

Example:
    Load data from PyTorch tensor files:

    >>> from distensor.data import FileSource
    >>> source = FileSource("/path/to/data", pattern="*.pt")
    >>> for sample in source:
    ...     print(sample["input_ids"].shape)
"""

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch

from distensor.core.exceptions import DataError


class DataSource(ABC):
    """Abstract base class for data sources.

    Data sources provide an iterable interface over samples, where each
    sample is a dictionary mapping field names to tensors. Sources must
    support state serialization for checkpoint/resume functionality.

    Subclasses must implement __iter__, __len__, state_dict, and load_state_dict.
    """

    @abstractmethod
    def __iter__(self) -> "DataSourceIterator":
        """Return an iterator over samples.

        Returns:
            Iterator yielding dict[str, torch.Tensor] samples.
        """

    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of samples.

        Returns:
            Total sample count, or -1 if unknown.
        """

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serialize current position for checkpointing.

        Returns:
            State dict with position information.
        """

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore position from checkpoint.

        Args:
            state: State dict from previous state_dict() call.
        """


class DataSourceIterator(ABC):
    """Abstract iterator for data sources."""

    @abstractmethod
    def __next__(self) -> dict[str, torch.Tensor]:
        """Return the next sample."""

    def __iter__(self) -> "DataSourceIterator":
        return self


class FileSource(DataSource):
    """Data source reading from local filesystem.

    Supports multiple file formats:
    - `.pt`, `.pth`: PyTorch tensor files
    - `.safetensors`: Safetensors format
    - `.npy`: NumPy arrays (converted to tensors)
    - `.jsonl`: JSON lines (for tokenized text data)

    Files are discovered via glob pattern and sorted for reproducibility.
    Optional shuffle randomizes file order per epoch.

    Args:
        path: Directory path containing data files.
        pattern: Glob pattern for file discovery (default: "*.pt").
        shuffle: Whether to shuffle file order per epoch.
        seed: Random seed for reproducible shuffling.

    Example:
        >>> source = FileSource("/data/train", pattern="shard_*.pt", shuffle=True, seed=42)
        >>> for sample in source:
        ...     process(sample)
    """

    def __init__(
        self,
        path: str | Path,
        pattern: str = "*.pt",
        shuffle: bool = False,
        seed: int | None = None,
    ) -> None:
        self._path = Path(path)
        self._pattern = pattern
        self._shuffle = shuffle
        self._seed = seed
        self._epoch = 0

        if not self._path.exists():
            raise DataError(
                f"Data path does not exist: {self._path}",
                {"path": str(self._path)},
            )

        if not self._path.is_dir():
            raise DataError(
                f"Data path is not a directory: {self._path}",
                {"path": str(self._path)},
            )

        # Discover files
        self._files = self._discover_files()
        if not self._files:
            raise DataError(
                f"No files matching pattern '{pattern}' in {self._path}",
                {"path": str(self._path), "pattern": pattern},
            )

        # Track position
        self._file_index = 0
        self._sample_offset = 0
        self._total_samples: int | None = None

    def _discover_files(self) -> list[Path]:
        """Discover and sort files matching the pattern."""
        files = list(self._path.glob(self._pattern))
        return sorted(files)  # Sort for reproducibility

    def _get_file_order(self) -> list[Path]:
        """Get file order for current epoch (possibly shuffled)."""
        if not self._shuffle:
            return self._files

        rng = random.Random(self._seed + self._epoch if self._seed else None)
        shuffled = self._files.copy()
        rng.shuffle(shuffled)
        return shuffled

    def __iter__(self) -> "FileSourceIterator":
        """Return an iterator over samples."""
        return FileSourceIterator(
            self,
            self._get_file_order(),
            self._file_index,
            self._sample_offset,
        )

    def __len__(self) -> int:
        """Return total samples (computed lazily on first call)."""
        if self._total_samples is None:
            self._total_samples = self._count_samples()
        return self._total_samples

    def _count_samples(self) -> int:
        """Count total samples across all files."""
        total = 0
        for file_path in self._files:
            total += self._count_file_samples(file_path)
        return total

    def _count_file_samples(self, file_path: Path) -> int:
        """Count samples in a single file."""
        ext = file_path.suffix.lower()

        if ext in (".pt", ".pth"):
            data = torch.load(file_path, weights_only=True, map_location="cpu")
            return self._get_sample_count(data)
        elif ext == ".safetensors":
            return self._count_safetensors_samples(file_path)
        elif ext == ".npy":
            import numpy as np

            data = np.load(file_path, allow_pickle=False)
            return data.shape[0] if data.ndim > 0 else 1
        elif ext == ".jsonl":
            with file_path.open() as f:
                return sum(1 for _ in f)
        else:
            raise DataError(
                f"Unsupported file format: {ext}",
                {"file": str(file_path), "extension": ext},
            )

    def _get_sample_count(self, data: Any) -> int:
        """Get sample count from loaded data."""
        if isinstance(data, torch.Tensor):
            return data.shape[0] if data.dim() > 0 else 1
        elif isinstance(data, dict):
            # Assume first tensor determines batch size
            for v in data.values():
                if isinstance(v, torch.Tensor):
                    return v.shape[0] if v.dim() > 0 else 1
            return 1
        elif isinstance(data, (list, tuple)):
            return len(data)
        return 1

    def _count_safetensors_samples(self, file_path: Path) -> int:
        """Count samples in safetensors file."""
        try:
            from safetensors import safe_open

            with safe_open(file_path, framework="pt") as f:
                keys = f.keys()
                if keys:
                    tensor = f.get_tensor(next(iter(keys)))
                    return tensor.shape[0] if tensor.dim() > 0 else 1
            return 0
        except ImportError:
            raise DataError(
                "safetensors package required for .safetensors files",
                {"file": str(file_path)},
            ) from None

    @property
    def files(self) -> list[Path]:
        """Return list of discovered files."""
        return self._files.copy()

    @property
    def num_files(self) -> int:
        """Return number of data files."""
        return len(self._files)

    @property
    def epoch(self) -> int:
        """Return current epoch number."""
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for shuffling.

        Args:
            epoch: Epoch number (affects file shuffle order).
        """
        self._epoch = epoch
        self._file_index = 0
        self._sample_offset = 0

    def state_dict(self) -> dict[str, Any]:
        """Serialize current position for checkpointing."""
        return {
            "path": str(self._path),
            "pattern": self._pattern,
            "epoch": self._epoch,
            "file_index": self._file_index,
            "sample_offset": self._sample_offset,
            "shuffle": self._shuffle,
            "seed": self._seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore position from checkpoint."""
        self._epoch = state.get("epoch", 0)
        self._file_index = state.get("file_index", 0)
        self._sample_offset = state.get("sample_offset", 0)


class SyntheticSource(DataSource):
    """Synthetic streaming data source.

    Generates deterministic token-like samples for toy training. Intended for
    sandbox/integration tests where reading real datasets is undesirable.

    Each sample is a dict with:
    - input_ids: int64 tensor [seq_len]
    - labels: int64 tensor [seq_len]

    Args:
        total_samples: Total samples to generate.
        seq_len: Sequence length for each sample.
        vocab_size: Vocabulary size for token generation.
        seed: RNG seed for deterministic generation.
    """

    def __init__(
        self,
        total_samples: int,
        seq_len: int = 16,
        vocab_size: int = 128,
        seed: int = 0,
    ) -> None:
        if total_samples < 0:
            raise DataError(
                "total_samples must be >= 0",
                {"total_samples": total_samples},
            )
        if seq_len <= 0:
            raise DataError("seq_len must be positive", {"seq_len": seq_len})
        if vocab_size <= 1:
            raise DataError("vocab_size must be > 1", {"vocab_size": vocab_size})

        self._total_samples = total_samples
        self._seq_len = seq_len
        self._vocab_size = vocab_size
        self._seed = seed
        self._index = 0

    def __iter__(self) -> "SyntheticSourceIterator":
        """Return an iterator over generated samples."""
        return SyntheticSourceIterator(
            source=self,
            start_index=self._index,
        )

    def __len__(self) -> int:
        """Return total number of samples."""
        return self._total_samples

    def state_dict(self) -> dict[str, Any]:
        """Serialize current position for checkpointing."""
        return {
            "total_samples": self._total_samples,
            "seq_len": self._seq_len,
            "vocab_size": self._vocab_size,
            "seed": self._seed,
            "index": self._index,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore position from checkpoint."""
        self._total_samples = int(state.get("total_samples", self._total_samples))
        self._seq_len = int(state.get("seq_len", self._seq_len))
        self._vocab_size = int(state.get("vocab_size", self._vocab_size))
        self._seed = int(state.get("seed", self._seed))
        self._index = int(state.get("index", 0))


class SyntheticSourceIterator(DataSourceIterator):
    """Iterator for SyntheticSource."""

    def __init__(self, source: SyntheticSource, start_index: int = 0) -> None:
        self._source = source
        self._i = start_index

        g = torch.Generator()
        g.manual_seed(source._seed)
        self._gen = g

    def __next__(self) -> dict[str, torch.Tensor]:
        """Return the next generated sample."""
        if self._i >= self._source._total_samples:
            raise StopIteration

        # Make generation deterministic by advancing generator in fixed steps.
        # This keeps checkpoint/resume stable given the same seed + index.
        input_ids = torch.randint(
            low=0,
            high=self._source._vocab_size,
            size=(self._source._seq_len,),
            dtype=torch.int64,
            generator=self._gen,
        )
        labels = (input_ids + 1) % self._source._vocab_size

        self._i += 1
        self._source._index = self._i
        return {"input_ids": input_ids, "labels": labels}


class FileSourceIterator(DataSourceIterator):
    """Iterator for FileSource."""

    def __init__(
        self,
        source: FileSource,
        file_order: list[Path],
        start_file_index: int = 0,
        start_sample_offset: int = 0,
    ) -> None:
        self._source = source
        self._file_order = file_order
        self._file_index = start_file_index
        self._sample_offset = start_sample_offset
        self._current_data: list[dict[str, torch.Tensor]] | None = None
        self._current_position = 0

    def __next__(self) -> dict[str, torch.Tensor]:
        """Return the next sample."""
        while True:
            # Load file if needed
            if self._current_data is None:
                if self._file_index >= len(self._file_order):
                    raise StopIteration
                self._load_current_file()

            # Return next sample from current file
            if self._current_position < len(self._current_data):
                sample = self._current_data[self._current_position]
                self._current_position += 1
                self._source._sample_offset = self._current_position
                return sample

            # Move to next file
            self._file_index += 1
            self._source._file_index = self._file_index
            self._source._sample_offset = 0
            self._current_data = None
            self._current_position = 0

    def _load_current_file(self) -> None:
        """Load the current file into memory."""
        file_path = self._file_order[self._file_index]
        ext = file_path.suffix.lower()

        try:
            if ext in (".pt", ".pth"):
                self._current_data = self._load_torch_file(file_path)
            elif ext == ".safetensors":
                self._current_data = self._load_safetensors_file(file_path)
            elif ext == ".npy":
                self._current_data = self._load_numpy_file(file_path)
            elif ext == ".jsonl":
                self._current_data = self._load_jsonl_file(file_path)
            else:
                raise DataError(
                    f"Unsupported file format: {ext}",
                    {"file": str(file_path), "extension": ext},
                )
        except DataError:
            raise
        except Exception as e:
            raise DataError(
                f"Failed to load file: {file_path}",
                {"file": str(file_path), "error": str(e)},
            ) from e

        # Skip to saved offset
        self._current_position = self._sample_offset
        self._sample_offset = 0

    def _load_torch_file(self, file_path: Path) -> list[dict[str, torch.Tensor]]:
        """Load samples from PyTorch file."""
        data = torch.load(file_path, weights_only=True, map_location="cpu")
        return self._data_to_samples(data)

    def _load_safetensors_file(self, file_path: Path) -> list[dict[str, torch.Tensor]]:
        """Load samples from safetensors file."""
        try:
            from safetensors import safe_open

            tensors = {}
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for key in f:
                    tensors[key] = f.get_tensor(key)
            return self._data_to_samples(tensors)
        except ImportError:
            raise DataError(
                "safetensors package required for .safetensors files",
                {"file": str(file_path)},
            ) from None

    def _load_numpy_file(self, file_path: Path) -> list[dict[str, torch.Tensor]]:
        """Load samples from NumPy file."""
        import numpy as np

        data = np.load(file_path, allow_pickle=False)
        tensor = torch.from_numpy(data)
        return self._data_to_samples(tensor)

    def _load_jsonl_file(self, file_path: Path) -> list[dict[str, torch.Tensor]]:
        """Load samples from JSONL file."""
        samples = []
        with file_path.open() as f:
            for line in f:
                obj = json.loads(line)
                sample = {}
                for key, value in obj.items():
                    if isinstance(value, list):
                        sample[key] = torch.tensor(value)
                    elif isinstance(value, (int, float)):
                        sample[key] = torch.tensor([value])
                    else:
                        # Skip non-tensor fields
                        continue
                samples.append(sample)
        return samples

    def _data_to_samples(self, data: Any) -> list[dict[str, torch.Tensor]]:
        """Convert loaded data to list of sample dicts."""
        if isinstance(data, torch.Tensor):
            # Single tensor: each row is a sample with key "data"
            if data.dim() == 0:
                return [{"data": data.unsqueeze(0)}]
            return [{"data": data[i]} for i in range(data.shape[0])]

        elif isinstance(data, dict):
            # Dict of tensors: slice each tensor
            first_key = next(iter(data.keys()))
            first_tensor = data[first_key]
            if not isinstance(first_tensor, torch.Tensor):
                return [data]

            num_samples = first_tensor.shape[0] if first_tensor.dim() > 0 else 1
            samples = []
            for i in range(num_samples):
                sample = {}
                for key, tensor in data.items():
                    if isinstance(tensor, torch.Tensor):
                        if tensor.dim() > 0 and tensor.shape[0] == num_samples:
                            sample[key] = tensor[i]
                        else:
                            sample[key] = tensor
                samples.append(sample)
            return samples

        elif isinstance(data, (list, tuple)):
            # List of samples
            samples = []
            for item in data:
                if isinstance(item, dict):
                    sample = {
                        k: v if isinstance(v, torch.Tensor) else torch.tensor(v)
                        for k, v in item.items()
                    }
                elif isinstance(item, torch.Tensor):
                    sample = {"data": item}
                else:
                    sample = {"data": torch.tensor(item)}
                samples.append(sample)
            return samples

        return [{"data": torch.tensor(data)}]
