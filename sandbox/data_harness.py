"""DataHarness - Test data utilities for sandbox training.

Provides utilities for generating test datasets, creating DataLoader instances,
and integrating with the sandbox training harness.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from distensor.core.config import ParallelConfig
from distensor.data import (
    BatchSplitter,
    DataLoader,
    DataSource,
    FileSource,
    LocalStreamManager,
    StreamManager,
)

if TYPE_CHECKING:
    from distensor.comm import WorkerClient

    # WorkerServiceStub still used for backward compatibility with APIs expecting raw stubs
    from distensor.proto.services_pb2_grpc import WorkerServiceStub

    # Type alias for either raw stub or WorkerClient
    WorkerStubLike = WorkerServiceStub | WorkerClient

logger = logging.getLogger(__name__)


@dataclass
class TestDataConfig:
    """Configuration for test data generation.

    Attributes:
        num_samples: Total number of samples to generate.
        sequence_length: Length of input sequences.
        vocab_size: Vocabulary size for token generation.
        hidden_size: Hidden dimension for embeddings/features.
        num_files: Number of data files to create.
        file_format: Format for data files ("pt", "safetensors", "npy", "jsonl").
        seed: Random seed for reproducibility.
    """

    num_samples: int = 1000
    sequence_length: int = 32
    vocab_size: int = 1000
    hidden_size: int = 128
    num_files: int = 4
    file_format: str = "pt"
    seed: int = 42


@dataclass
class DataHarnessConfig:
    """Configuration for the data harness.

    Attributes:
        global_batch_size: Total samples per optimization step.
        micro_batch_size: Samples per micro-batch for pipeline parallelism.
        prefetch_batches: Number of batches to prefetch.
        num_io_workers: Number of I/O threads for prefetching.
        shuffle: Whether to shuffle data each epoch.
        drop_last: Whether to drop incomplete final batch.
    """

    global_batch_size: int = 64
    micro_batch_size: int = 8
    prefetch_batches: int = 4
    num_io_workers: int = 2
    shuffle: bool = True
    drop_last: bool = True


class TestDataGenerator:
    """Generates test datasets for sandbox training.

    Creates synthetic data in various formats (PT, safetensors, NumPy, JSONL)
    for testing the data pipeline with the training harness.

    Example:
        >>> generator = TestDataGenerator(TestDataConfig(num_samples=100))
        >>> data_dir = generator.generate()
        >>> print(f"Data written to {data_dir}")
    """

    def __init__(self, config: TestDataConfig | None = None) -> None:
        """Initialize the test data generator.

        Args:
            config: Configuration for data generation.
        """
        self._config = config or TestDataConfig()
        self._temp_dir: Path | None = None
        torch.manual_seed(self._config.seed)

    def generate(self, output_dir: str | Path | None = None) -> Path:
        """Generate test data files.

        Args:
            output_dir: Directory to write files. Creates temp dir if None.

        Returns:
            Path to the directory containing generated files.
        """
        if output_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="distensor_test_data_"))
            output_dir = self._temp_dir
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        samples_per_file = self._config.num_samples // self._config.num_files
        remaining = self._config.num_samples % self._config.num_files

        for file_idx in range(self._config.num_files):
            num_samples = samples_per_file + (1 if file_idx < remaining else 0)
            self._generate_file(output_dir, file_idx, num_samples)

        logger.info(
            f"Generated {self._config.num_samples} samples across "
            f"{self._config.num_files} {self._config.file_format} files in {output_dir}"
        )
        return output_dir

    def _generate_file(self, output_dir: Path, file_idx: int, num_samples: int) -> Path:
        """Generate a single data file."""
        fmt = self._config.file_format.lower()

        if fmt in ("pt", "pth"):
            return self._generate_pytorch_file(output_dir, file_idx, num_samples)
        elif fmt == "safetensors":
            return self._generate_safetensors_file(output_dir, file_idx, num_samples)
        elif fmt == "npy":
            return self._generate_numpy_file(output_dir, file_idx, num_samples)
        elif fmt == "jsonl":
            return self._generate_jsonl_file(output_dir, file_idx, num_samples)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    def _generate_pytorch_file(self, output_dir: Path, file_idx: int, num_samples: int) -> Path:
        """Generate a PyTorch .pt file."""
        data = self._generate_batch_data(num_samples)
        file_path = output_dir / f"shard_{file_idx:04d}.pt"
        torch.save(data, file_path)
        return file_path

    def _generate_safetensors_file(self, output_dir: Path, file_idx: int, num_samples: int) -> Path:
        """Generate a safetensors file."""
        from safetensors.torch import save_file

        data = self._generate_batch_data(num_samples)
        file_path = output_dir / f"shard_{file_idx:04d}.safetensors"
        save_file(data, file_path)
        return file_path

    def _generate_numpy_file(self, output_dir: Path, file_idx: int, num_samples: int) -> Path:
        """Generate a NumPy .npy file."""
        import numpy as np

        # NumPy only supports single arrays, so we combine input_ids
        input_ids = torch.randint(
            0, self._config.vocab_size, (num_samples, self._config.sequence_length)
        )
        file_path = output_dir / f"shard_{file_idx:04d}.npy"
        np.save(file_path, input_ids.numpy())
        return file_path

    def _generate_jsonl_file(self, output_dir: Path, file_idx: int, num_samples: int) -> Path:
        """Generate a JSONL file."""
        file_path = output_dir / f"shard_{file_idx:04d}.jsonl"
        with file_path.open("w") as f:
            for _ in range(num_samples):
                sample = {
                    "input_ids": torch.randint(
                        0, self._config.vocab_size, (self._config.sequence_length,)
                    ).tolist(),
                    "labels": torch.randint(
                        0, self._config.vocab_size, (self._config.sequence_length,)
                    ).tolist(),
                }
                f.write(json.dumps(sample) + "\n")
        return file_path

    def _generate_batch_data(self, num_samples: int) -> dict[str, torch.Tensor]:
        """Generate batch data as dict of tensors."""
        return {
            "input_ids": torch.randint(
                0, self._config.vocab_size, (num_samples, self._config.sequence_length)
            ),
            "labels": torch.randint(
                0, self._config.vocab_size, (num_samples, self._config.sequence_length)
            ),
            "attention_mask": torch.ones(
                num_samples, self._config.sequence_length, dtype=torch.long
            ),
        }

    def cleanup(self) -> None:
        """Remove temporary directory if created."""
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir)
            self._temp_dir = None

    def __enter__(self) -> TestDataGenerator:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit - cleanup temp files."""
        self.cleanup()


class InMemoryDataSource(DataSource):
    """In-memory data source for testing without file I/O.

    Useful for unit tests and quick iteration without creating files.

    Example:
        >>> source = InMemoryDataSource(num_samples=100, seq_len=32, vocab_size=1000)
        >>> for sample in source:
        ...     print(sample["input_ids"].shape)
    """

    def __init__(
        self,
        num_samples: int = 100,
        seq_len: int = 32,
        vocab_size: int = 1000,
        seed: int = 42,
    ) -> None:
        """Initialize in-memory data source.

        Args:
            num_samples: Number of samples to generate.
            seq_len: Sequence length.
            vocab_size: Vocabulary size.
            seed: Random seed.
        """
        self._num_samples = num_samples
        self._seq_len = seq_len
        self._vocab_size = vocab_size
        self._seed = seed
        self._position = 0

        torch.manual_seed(seed)
        self._data = self._generate_samples()

    def _generate_samples(self) -> list[dict[str, torch.Tensor]]:
        """Generate all samples upfront."""
        samples = []
        for _ in range(self._num_samples):
            samples.append(
                {
                    "input_ids": torch.randint(0, self._vocab_size, (self._seq_len,)),
                    "labels": torch.randint(0, self._vocab_size, (self._seq_len,)),
                    "attention_mask": torch.ones(self._seq_len, dtype=torch.long),
                }
            )
        return samples

    def __iter__(self) -> InMemoryDataSource:
        """Reset and return iterator."""
        self._position = 0
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        """Get next sample."""
        if self._position >= len(self._data):
            raise StopIteration
        sample = self._data[self._position]
        self._position += 1
        return sample

    def __len__(self) -> int:
        """Return total number of samples."""
        return self._num_samples

    def state_dict(self) -> dict[str, Any]:
        """Return state for checkpointing."""
        return {"position": self._position, "seed": self._seed}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore state from checkpoint."""
        self._position = state.get("position", 0)


class DataHarness:
    """Harness for data pipeline testing in the sandbox.

    Integrates the data module with the training harness, providing:
    - Test data generation
    - DataLoader creation with proper configuration
    - StreamManager setup for worker communication

    Example:
        >>> with DataHarness() as harness:
        ...     # Generate test data
        ...     data_dir = harness.generate_test_data()
        ...
        ...     # Create DataLoader
        ...     loader = harness.create_loader(data_dir)
        ...
        ...     # Iterate
        ...     for batch in loader:
        ...         print(f"Batch: {batch['input_ids'].shape}")
    """

    def __init__(
        self,
        data_config: TestDataConfig | None = None,
        harness_config: DataHarnessConfig | None = None,
    ) -> None:
        """Initialize the data harness.

        Args:
            data_config: Configuration for test data generation.
            harness_config: Configuration for data loading.
        """
        self._data_config = data_config or TestDataConfig()
        self._harness_config = harness_config or DataHarnessConfig()
        self._generator: TestDataGenerator | None = None
        self._data_dir: Path | None = None
        self._loader: DataLoader | None = None

    def generate_test_data(self, output_dir: str | Path | None = None) -> Path:
        """Generate test data files.

        Args:
            output_dir: Directory to write files. Uses temp dir if None.

        Returns:
            Path to the data directory.
        """
        self._generator = TestDataGenerator(self._data_config)
        self._data_dir = self._generator.generate(output_dir)
        return self._data_dir

    def create_source(
        self,
        path: str | Path | None = None,
        in_memory: bool = False,
    ) -> DataSource:
        """Create a data source.

        Args:
            path: Path to data files. Uses generated data if None.
            in_memory: If True, creates InMemoryDataSource instead of FileSource.

        Returns:
            DataSource instance.
        """
        if in_memory:
            return InMemoryDataSource(
                num_samples=self._data_config.num_samples,
                seq_len=self._data_config.sequence_length,
                vocab_size=self._data_config.vocab_size,
                seed=self._data_config.seed,
            )

        if path is None:
            if self._data_dir is None:
                self.generate_test_data()
            path = self._data_dir

        pattern = f"*.{self._data_config.file_format}"
        return FileSource(
            path=path,
            pattern=pattern,
            shuffle=self._harness_config.shuffle,
            seed=self._data_config.seed,
        )

    def create_loader(
        self,
        source: DataSource | str | Path | None = None,
        parallel_config: ParallelConfig | None = None,
        job_id: str | None = None,
        worker_stubs: dict[str, WorkerServiceStub] | None = None,
        dp_assignments: dict[int, list[str]] | None = None,
    ) -> DataLoader:
        """Create a DataLoader for training.

        Args:
            source: DataSource, path to data, or None (uses generated data).
            parallel_config: Parallelism configuration.
            job_id: Job ID for the training job.
            worker_stubs: gRPC stubs for workers (empty dict for local mode).
            dp_assignments: DP rank to worker ID mapping.

        Returns:
            Configured DataLoader.
        """
        # Create source if needed
        if source is None:
            source = self.create_source()
        elif isinstance(source, (str, Path)):
            source = self.create_source(source)

        # Default parallel config
        if parallel_config is None:
            parallel_config = ParallelConfig(
                data_parallel=1,
                tensor_parallel=1,
                pipeline_parallel=1,
            )

        # Default job ID
        if job_id is None:
            import uuid

            job_id = str(uuid.uuid4())

        # Default stubs and assignments (local mode)
        if worker_stubs is None:
            worker_stubs = {}
        if dp_assignments is None:
            dp_assignments = {}

        # NOTE: The actual DataLoader API differs from this call signature.
        # This harness uses an extended constructor that includes job_id and worker_stubs.
        # The actual DataLoader takes: source, global_batch_size, micro_batch_size,
        # dp_degree, prefetch_batches, num_workers, shuffle, seed, drop_last, pin_memory,
        # stream_manager
        dp_degree = parallel_config.data_parallel if parallel_config else 1

        self._loader = DataLoader(
            source=source,
            global_batch_size=self._harness_config.global_batch_size,
            micro_batch_size=self._harness_config.micro_batch_size,
            dp_degree=dp_degree,
            prefetch_batches=self._harness_config.prefetch_batches,
            num_workers=self._harness_config.num_io_workers,
            shuffle=self._harness_config.shuffle,
            seed=self._data_config.seed,
            drop_last=self._harness_config.drop_last,
        )
        return self._loader

    def create_batch_splitter(self) -> BatchSplitter:
        """Create a batch splitter for manual batch handling."""
        return BatchSplitter()

    def create_local_stream_manager(
        self,
        micro_batch_size: int | None = None,
    ) -> LocalStreamManager:
        """Create a local stream manager for testing without workers.

        Args:
            micro_batch_size: Size of each micro-batch.

        Returns:
            LocalStreamManager for local testing.
        """
        if micro_batch_size is None:
            micro_batch_size = self._harness_config.micro_batch_size

        return LocalStreamManager(
            micro_batch_size=micro_batch_size,
        )

    def create_stream_manager(
        self,
        worker_stubs: dict[int, WorkerStubLike] | None = None,
        micro_batch_size: int | None = None,
    ) -> StreamManager:
        """Create a stream manager for distributed training.

        Args:
            worker_stubs: Dict mapping DP rank to WorkerServiceStub or WorkerClient.
            micro_batch_size: Size of each micro-batch.

        Returns:
            StreamManager for distributed streaming.
        """
        if micro_batch_size is None:
            micro_batch_size = self._harness_config.micro_batch_size

        return StreamManager(
            worker_stubs=worker_stubs,
            micro_batch_size=micro_batch_size,
        )

    def get_legacy_data_list(
        self,
        num_batches: int = 10,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Create legacy-format data list for backward compatibility.

        Returns data in the format expected by the old train_epoch() signature.

        Args:
            num_batches: Number of batches to generate.

        Returns:
            List of (batch, labels) tuples.
        """
        batch_size = self._harness_config.global_batch_size
        seq_len = self._data_config.sequence_length
        vocab_size = self._data_config.vocab_size

        torch.manual_seed(self._data_config.seed)

        data = []
        for _ in range(num_batches):
            batch = torch.randint(0, vocab_size, (batch_size, seq_len))
            labels = torch.randint(0, vocab_size, (batch_size, seq_len))
            data.append((batch, labels))
        return data

    @property
    def data_dir(self) -> Path | None:
        """Return the path to generated test data."""
        return self._data_dir

    @property
    def loader(self) -> DataLoader | None:
        """Return the current DataLoader instance."""
        return self._loader

    def cleanup(self) -> None:
        """Clean up resources."""
        if self._loader is not None:
            self._loader.close()
            self._loader = None
        if self._generator is not None:
            self._generator.cleanup()
            self._generator = None

    def __enter__(self) -> DataHarness:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.cleanup()


def create_test_batches(
    num_batches: int = 10,
    batch_size: int = 32,
    seq_len: int = 16,
    vocab_size: int = 1000,
    seed: int = 42,
) -> list[dict[str, torch.Tensor]]:
    """Create test batches directly as dicts (no file I/O).

    Convenience function for quick testing.

    Args:
        num_batches: Number of batches to generate.
        batch_size: Samples per batch.
        seq_len: Sequence length.
        vocab_size: Vocabulary size.
        seed: Random seed.

    Returns:
        List of batch dicts with input_ids, labels, attention_mask.
    """
    torch.manual_seed(seed)

    batches = []
    for _ in range(num_batches):
        batches.append(
            {
                "input_ids": torch.randint(0, vocab_size, (batch_size, seq_len)),
                "labels": torch.randint(0, vocab_size, (batch_size, seq_len)),
                "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            }
        )
    return batches
