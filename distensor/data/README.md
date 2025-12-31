# Data Pipeline Module

The `distensor.data` module provides user-side data loading, serialization, and streaming utilities. It is designed to work with standard PyTorch `DataLoader` patterns while enabling efficient transport to distributed workers.

## Design Overview

Data flows from the User Process (Driver) to the Worker Mesh.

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
│                                          │ Serialization│               │
│                                          │ (Byte Stream)│               │
│                                          └──────┬───────┘               │
│                                                 │                       │
│                                                 ▼                       │
│                                          ┌──────────────┐               │
│                                          │ RPC Transport│               │
│                                          │ (Scheduler)  │               │
│                                          └──────┬───────┘               │
│                                                 │                       │
└─────────────────────────────────────────────────┼───────────────────────┘
                                                  │
                                                  │  gRPC (ForwardMicrobatch)
                                                  ▼
                              ┌─────────────────────────────────┐
                              │   Stage 0 Workers (DP replicas) │
                              └─────────────────────────────────┘
```

## Core Components

### 1. DataSource (Abstract Base Class)
Abstracts the storage backend (Local Files, S3, GCS).
*   **`FileSource`**: Reference implementation for local files (`.pt`, `.safetensors`, `.jsonl`).
*   **Checkpointing**: All sources must implement `state_dict()` to save iteration position.

### 2. DataLoader
A drop-in replacement for `torch.utils.data.DataLoader` that adds:
*   **Global Batch Size**: Computes `gradient_accumulation_steps` automatically.
*   **Stateful Resume**: Can be checkpointed and restored.
*   **Async Prefetching**: Uses a `PrefetchQueue` to hide I/O latency.

```python
loader = DataLoader(
    source=FileSource("/data"),
    global_batch_size=256,
    micro_batch_size=32,
    dp_degree=4
)
```

### 3. BatchSplitter
A utility used by `Trainer` (and `StreamManager`) to slice a global batch into:
1.  **DP Shards**: One slice per Data Parallel replica.
2.  **Micro-Batches**: Smaller chunks for pipeline execution.

### 4. Serialization
Optimized serialization routines for PyTorch tensors.
*   `serialize_batch(batch)`: Converts a `dict[str, Tensor]` to bytes.
*   `deserialize_batch(bytes)`: Reconstructs the batch on the worker.

### 5. StreamManager (Low-Level)
A standalone class for streaming batches to workers.
*   **Note**: The high-level `Trainer` class uses its own internal scheduling logic (`PipelineScheduler`) which leverages `distensor.data.streaming` utilities but does not use `StreamManager` directly.
*   `StreamManager` is useful for building custom training loops or data-push architectures.

## Extension Points

### Adding a New Data Source
Implement `DataSource` and `DataSourceIterator`.

```python
class S3Source(DataSource):
    def __iter__(self): ...
    def state_dict(self): ...
```

### Custom Serialization
You can use `distensor.data.streaming` as a reference to implement compression (e.g., LZ4) before wire transport.

## Checkpoint/Resume
The `DataLoader` tracks its position. When `Trainer.save_checkpoint` is called, it can include the loader state.

```python
state = loader.state_dict()
# Save to disk...
# Later:
loader.load_state_dict(state)
```

## Performance Tips
*   **Pre-sharding**: Store data in chunks (100MB-500MB) to allow parallel prefetching.
*   **Pin Memory**: Use `pin_memory=True` in `DataLoader` if you have ample RAM.
*   **Workers**: `num_workers=4` is usually sufficient for maximizing IO/network throughput.
