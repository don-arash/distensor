# Data Pipeline Module

The `distensor.data` module provides user-side data loading with streaming to distributed workers. Data loading runs entirely on the user's process, allowing familiar data loading patterns while avoiding credential management on workers.

## Design Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          USER'S PROCESS                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐             │
│  │  DataSource  │────▶│ PrefetchQueue│────▶│  DataLoader  │             │
│  │  (FileSource)│     │  (async I/O) │     │              │             │
│  └──────────────┘     └──────────────┘     └──────┬───────┘             │ 
│                                                   │                     │
│                                    for batch in loader:                 │
│                                                   │                     │
│                                                   ▼                     │
│                                          ┌──────────────┐               │
│                                          │ BatchSplitter│               │
│                                          │  (DP + micro)│               │
│                                          └──────┬───────┘               │
│                                                 │                       │
│                                                 ▼                       │
│                                          ┌──────────────┐               │
│                                          │StreamManager │               │
│                                          │   (gRPC)     │               │
│                                          └──────┬───────┘               │
│                                                 │                       │
└─────────────────────────────────────────────────┼───────────────────────┘
                                                  │
                                                  │  Network
                                                  ▼
                              ┌─────────────────────────────────┐
                              │   Stage 0 Workers (DP replicas) │
                              └─────────────────────────────────┘
```

## Core Components

### 1. DataSource (Abstract Base Class)

The foundation for all data sources. Implement this to add new data backends.

```python
from abc import ABC, abstractmethod
from typing import Any, Iterator
import torch

class DataSource(ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield samples as dicts of tensors."""
    
    @abstractmethod
    def __len__(self) -> int:
        """Return total samples (-1 if unknown)."""
    
    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serialize position for checkpointing."""
    
    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore position from checkpoint."""
```

### 2. FileSource (Built-in Implementation)

Reads from local filesystem with support for multiple formats:

| Format | Extension | Description |
|--------|-----------|-------------|
| PyTorch | `.pt`, `.pth` | `torch.save()` format |
| Safetensors | `.safetensors` | HuggingFace safetensors |
| NumPy | `.npy` | NumPy arrays |
| JSONL | `.jsonl` | JSON lines (tokenized text) |

```python
from distensor.data import FileSource

# Basic usage
source = FileSource("/data/train", pattern="*.pt")

# With shuffling per epoch
source = FileSource("/data/train", pattern="shard_*.pt", shuffle=True, seed=42)
source.set_epoch(5)  # Changes shuffle order

# Iterate
for sample in source:
    print(sample["input_ids"].shape)
```

### 3. DataLoader

Coordinates source iteration, prefetching, and batch assembly:

```python
from distensor.data import DataLoader, FileSource

source = FileSource("/data/train")
loader = DataLoader(
    source=source,
    global_batch_size=256,    # Total samples per optimization step
    micro_batch_size=32,      # Samples per forward pass
    dp_degree=4,              # Data parallel replicas
    prefetch_batches=4,       # Batches to prefetch
    shuffle=True,
    seed=42,
)

# Computed: gradient_accum_steps = 256 / (32 * 4) = 2
print(f"Gradient accumulation: {loader.gradient_accum_steps}")

for batch in loader:
    result = model.forward_backward(batch)
    optimizer.step()
```

### 4. BatchSplitter

Splits batches for data parallelism and micro-batching:

```python
from distensor.data import BatchSplitter, collate_samples

# Collate samples into a batch
samples = [{"x": torch.randn(10)} for _ in range(64)]
batch = collate_samples(samples)  # {"x": [64, 10]}

# Split for DP
splitter = BatchSplitter()
dp_batches = splitter.split_for_dp(batch, dp_degree=4)  # 4 batches of 16

# Split into micro-batches
micros = splitter.split_into_microbatches(dp_batches[0], micro_batch_size=4)  # 4 batches of 4
```

### 5. PrefetchQueue

Async prefetching to hide I/O latency:

```python
from distensor.data import PrefetchQueue, FileSource

source = FileSource("/data/train")
prefetch = PrefetchQueue(
    source=source,
    batch_size=32,
    max_batches=4,      # Queue depth
    num_workers=2,      # I/O threads
    pin_memory=True,    # For faster GPU transfer
)

with prefetch:
    for batch in prefetch:
        process(batch)
```

### 6. StreamManager

Streams batches to distributed workers via gRPC:

```python
from distensor.data import StreamManager

# With real workers
manager = StreamManager(
    worker_stubs={0: stub_0, 1: stub_1},  # DP rank -> gRPC stub
    micro_batch_size=32,
)

for batch in loader:
    results = manager.stream_batch(batch)
    for r in results:
        print(f"DP {r.dp_rank}: {r.bytes_sent} bytes, {r.latency_ms:.1f}ms")
```

For local testing without workers:

```python
from distensor.data import LocalStreamManager

manager = LocalStreamManager(micro_batch_size=32)
manager.stream_batch(batch)
micros = manager.get_microbatches()  # Collected locally
```

---

## Extension Points

### Adding a New Data Source

Implement `DataSource` for custom storage backends:

```python
from distensor.data.sources import DataSource, DataSourceIterator
import torch
from typing import Any

class S3Source(DataSource):
    """Data source reading from S3."""
    
    def __init__(
        self,
        bucket: str,
        prefix: str,
        aws_profile: str | None = None,
    ) -> None:
        self._bucket = bucket
        self._prefix = prefix
        self._profile = aws_profile
        self._files = self._list_objects()
        self._position = 0
    
    def _list_objects(self) -> list[str]:
        """List S3 objects matching prefix."""
        import boto3
        session = boto3.Session(profile_name=self._profile)
        s3 = session.client("s3")
        response = s3.list_objects_v2(Bucket=self._bucket, Prefix=self._prefix)
        return sorted([obj["Key"] for obj in response.get("Contents", [])])
    
    def __iter__(self) -> "S3SourceIterator":
        return S3SourceIterator(self)
    
    def __len__(self) -> int:
        return -1  # Unknown without scanning all files
    
    def state_dict(self) -> dict[str, Any]:
        return {
            "bucket": self._bucket,
            "prefix": self._prefix,
            "position": self._position,
        }
    
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._position = state.get("position", 0)


class S3SourceIterator(DataSourceIterator):
    def __init__(self, source: S3Source) -> None:
        self._source = source
        self._file_idx = source._position
        self._current_samples: list[dict] | None = None
        self._sample_idx = 0
    
    def __next__(self) -> dict[str, torch.Tensor]:
        while True:
            if self._current_samples is None:
                if self._file_idx >= len(self._source._files):
                    raise StopIteration
                self._current_samples = self._load_file(self._file_idx)
                self._sample_idx = 0
            
            if self._sample_idx < len(self._current_samples):
                sample = self._current_samples[self._sample_idx]
                self._sample_idx += 1
                return sample
            
            self._file_idx += 1
            self._source._position = self._file_idx
            self._current_samples = None
    
    def _load_file(self, idx: int) -> list[dict[str, torch.Tensor]]:
        import boto3
        import io
        
        s3 = boto3.client("s3")
        key = self._source._files[idx]
        response = s3.get_object(Bucket=self._source._bucket, Key=key)
        data = torch.load(io.BytesIO(response["Body"].read()), weights_only=True)
        
        # Convert to list of samples (same logic as FileSource)
        return self._data_to_samples(data)
```

### Adding a New Serialization Format

Extend `FileSource` or create a specialized source:

```python
from distensor.data.sources import FileSource
from pathlib import Path
import torch

class ParquetSource(FileSource):
    """FileSource with Parquet support."""
    
    def __init__(self, path: str, **kwargs) -> None:
        # Override pattern to include parquet
        super().__init__(path, pattern="*.parquet", **kwargs)
    
    def _count_file_samples(self, file_path: Path) -> int:
        import pyarrow.parquet as pq
        return pq.read_metadata(file_path).num_rows
    
    # Override in iterator
    def _load_parquet_file(self, file_path: Path) -> list[dict[str, torch.Tensor]]:
        import pyarrow.parquet as pq
        
        table = pq.read_table(file_path)
        df = table.to_pandas()
        
        samples = []
        for _, row in df.iterrows():
            sample = {}
            for col in df.columns:
                value = row[col]
                if isinstance(value, list):
                    sample[col] = torch.tensor(value)
                else:
                    sample[col] = torch.tensor([value])
            samples.append(sample)
        return samples
```

### Custom Streaming Backend

Replace gRPC with a different transport:

```python
from distensor.data.streaming import StreamManager, StreamResult
import torch
from typing import Any

class ZMQStreamManager(StreamManager):
    """Stream batches via ZeroMQ instead of gRPC."""
    
    def __init__(
        self,
        worker_addresses: dict[int, str],  # DP rank -> ZMQ address
        micro_batch_size: int = 32,
    ) -> None:
        super().__init__(worker_stubs=None, micro_batch_size=micro_batch_size)
        self._addresses = worker_addresses
        self._sockets = self._create_sockets()
    
    def _create_sockets(self) -> dict[int, Any]:
        import zmq
        context = zmq.Context()
        sockets = {}
        for dp_rank, addr in self._addresses.items():
            sock = context.socket(zmq.PUSH)
            sock.connect(addr)
            sockets[dp_rank] = sock
        return sockets
    
    def _stream_to_worker(
        self,
        dp_rank: int,
        batch: dict[str, torch.Tensor],
        step: int,
    ) -> StreamResult:
        import time
        from distensor.data.streaming import serialize_batch
        
        start = time.perf_counter()
        
        micros = self._splitter.split_into_microbatches(batch, self._micro_batch_size)
        total_bytes = 0
        
        for micro_id, micro in enumerate(micros):
            data = serialize_batch(micro)
            total_bytes += len(data)
            self._sockets[dp_rank].send(data)
        
        elapsed_ms = (time.perf_counter() - start) * 1000
        
        return StreamResult(
            success=True,
            dp_rank=dp_rank,
            micro_batch_id=len(micros) - 1,
            bytes_sent=total_bytes,
            latency_ms=elapsed_ms,
        )
```

### Custom Serialization

Override tensor serialization for compression or custom formats:

```python
import torch
import lz4.frame
from distensor.data.streaming import serialize_batch, deserialize_batch

def serialize_batch_compressed(batch: dict[str, torch.Tensor]) -> bytes:
    """Serialize with LZ4 compression."""
    raw = serialize_batch(batch)
    return lz4.frame.compress(raw)

def deserialize_batch_compressed(data: bytes) -> dict[str, torch.Tensor]:
    """Deserialize LZ4-compressed batch."""
    raw = lz4.frame.decompress(data)
    return deserialize_batch(raw)

# Use in custom StreamManager
class CompressedStreamManager(StreamManager):
    def _send_microbatch(self, dp_rank, micro_batch_id, data, step):
        # data is already serialized, compress it
        compressed = lz4.frame.compress(data)
        # ... send compressed data
```

---

## Checkpoint/Resume

Data position is tracked for checkpoint/resume:

```python
from distensor.data import DataLoader, FileSource

loader = DataLoader(FileSource("/data"), global_batch_size=256, micro_batch_size=32)

# Train for a while
for i, batch in enumerate(loader):
    if i == 100:
        break

# Save state
state = loader.state_dict()

# Later, restore
loader2 = DataLoader(FileSource("/data"), global_batch_size=256, micro_batch_size=32)
loader2.load_state_dict(state)

# Continues from batch 100
for batch in loader2:
    ...
```

State includes:
- Current epoch and batch index
- Source position (file index, sample offset)
- RNG state for reproducible shuffling

---

## Batch Semantics

```
Global Batch (2048 samples)
├── Per DP Replica (256 samples each, 8 replicas)
│   └── Micro-batches (8 × 32 samples)
│       └── Pipelined through PP stages

global_batch_size = 2048
dp_degree = 8
micro_batch_size = 32
gradient_accum_steps = 2048 / (8 * 32) = 8
```

The DataLoader yields global batches. Splitting for DP replicas and micro-batches happens either:
1. In `forward_backward()` (recommended)
2. Manually via `BatchSplitter`
3. Automatically in `StreamManager.stream_batch()`

---

## Testing

Run the data module tests:

```bash
# All data tests
make test-data  # or:
uv run python -m unittest discover -t . -s tests/data -p 'test_*.py' -v

# Specific test file
uv run python -m unittest tests.data.test_sources -v
```

For integration tests with the sandbox mesh:

```bash
# Start sandbox
make sandbox-up

# Run integration tests
make sandbox-test
```

---

## Performance Tips

1. **Prefetch depth**: Set `prefetch_batches` based on I/O latency and batch processing time
2. **Pin memory**: Enable `pin_memory=True` for faster CPU→GPU transfer
3. **File sharding**: Pre-shard data into ~100MB-1GB files for parallel loading
4. **Compression**: Use safetensors format for faster loading than pickle-based .pt
5. **Workers**: Set `num_workers` based on I/O bandwidth (typically 2-4)

---

## Error Handling

All data errors raise `DataError`:

```python
from distensor.core.exceptions import DataError

try:
    source = FileSource("/nonexistent")
except DataError as e:
    print(f"Error: {e.message}")
    print(f"Details: {e.details}")
```

Common errors:
- Path does not exist
- No files matching pattern
- Batch size not divisible by DP degree
- Incompatible checkpoint state

