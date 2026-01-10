# Plan 09: Data Pipeline - User-Side Loading & Streaming

## Overview

Implement the data loading pipeline that runs entirely on the user's process and streams batches to workers. This design keeps data handling simple, allows users to use familiar data loading patterns, and avoids credential management on workers.

---

## Objectives

1. Implement DataLoader with streaming to workers
2. Create FileSource for local filesystem (extensible to cloud)
3. Build async prefetching for I/O hiding
4. Handle batch semantics (global vs micro)
5. Support checkpoint/resume of data position

---

## Deliverables

### D9.1: Data Module Structure

```
distensor/
└── data/
    ├── __init__.py           # Public exports: DataLoader, FileSource
    ├── loader.py             # Main DataLoader class
    ├── sources.py            # Data source abstractions
    ├── prefetch.py           # Async prefetching
    ├── batching.py           # Batch handling and splitting
    ├── streaming.py          # Stream batches to workers
    └── state.py              # Data position tracking for checkpoints
```

### D9.2: Data Source Abstraction (`sources.py`)

**Abstract Base: `DataSource`**

```
DataSource:
    @abstractmethod
    __iter__() -> Iterator[Dict[str, Tensor]]
    
    @abstractmethod
    __len__() -> int  # Total samples (if known)
    
    @abstractmethod
    state_dict() -> Dict  # For checkpointing
    
    @abstractmethod
    load_state_dict(state_dict)  # For resuming
```

**FileSource Implementation:**

```
FileSource(path: str, pattern: str = "*.pt")
```

**Supported Formats:**
- `.pt` / `.pth` - PyTorch tensors
- `.safetensors` - Safetensors format
- `.npy` - NumPy arrays (converted to tensors)
- `.jsonl` - JSON lines (for tokenized text)

**File Discovery:**
- Glob pattern matching
- Sorted file list for reproducibility
- Support for sharded datasets (file_000.pt, file_001.pt, ...)

**Iteration:**
- Stream through files sequentially
- Load one file at a time (memory efficient)
- Shuffle file order per epoch (optional)

**Design Choice:**
- Data is assumed pre-processed (ready to feed to model)
- No transforms - disTensor handles distribution, not preprocessing
- Local files first, extensible to cloud sources later

**Future Cloud Sources:**
```
# Planned but not in initial implementation
S3Source("s3://bucket/prefix/")
GCSSource("gs://bucket/prefix/")
HFSource("dataset/name")
```

### D9.3: DataLoader (`loader.py`)

**Initialization:**

```
data_loader = ds.data.DataLoader(
    source: DataSource,
    global_batch_size: int,
    micro_batch_size: int,
    prefetch_batches: int = 4,
    num_workers: int = 4,            # I/O workers (not training workers)
    shuffle: bool = True,
    seed: int = None,
    drop_last: bool = True,
)
```

**Key Attributes:**
- `source` - Data source
- `global_batch_size` - Samples per optimization step
- `micro_batch_size` - Samples per forward pass
- `gradient_accum_steps` - Computed: global / (micro × DP)

**Iteration:**
```
for step, batch in enumerate(data_loader):
    result = model.forward_backward(batch)
    ...
```

**What `batch` Contains:**
- Full global batch (will be split by forward_backward)
- Dict of tensors: `{"input_ids": Tensor, "labels": Tensor, ...}`

**Batch Semantics:**
```
Global Batch (2048 samples)
├── Per DP Replica (256 samples each, 8 replicas)
│   └── Micro-batches (8 × 32 samples)
│       └── Pipelined through PP stages
```

### D9.4: Async Prefetching (`prefetch.py`)

**Purpose:** Hide I/O latency by loading ahead

**PrefetchQueue:**

```
PrefetchQueue:
    max_batches: int           # Queue depth
    
    start() -> None            # Begin prefetching
    stop() -> None             # Stop prefetch workers
    get() -> Batch             # Get next batch (blocking)
    qsize() -> int             # Current queue size
```

**Implementation:**
- Background thread pool for I/O
- Thread-safe queue with bounded size
- Graceful handling of end-of-data

**Prefetch Worker:**
- Reads from source
- Collates into batches
- Adds to queue
- Handles exceptions gracefully

**Memory Management:**
- `max_batches` limits memory usage
- Batches pinned to CPU memory for fast GPU transfer
- Automatic cleanup on DataLoader close

### D9.5: Batch Handling (`batching.py`)

**Collation:**
- Stack samples into batch tensors
- Handle variable-length sequences (padding)
- Support nested dictionaries

**Splitting:**
- Split global batch for DP replicas
- Split DP batch into micro-batches

**Batch Splitter:**

```
BatchSplitter:
    split_for_dp(batch, dp_degree) -> List[Batch]
    split_into_microbatches(batch, micro_batch_size) -> List[Batch]
```

**Design Choice:**
- Splitting happens in DataLoader, before streaming
- Each DP replica gets its shard
- Micro-batches sent sequentially for pipeline

### D9.6: Streaming to Workers (`streaming.py`)

**Purpose:** Send batches from user process to first PP stage workers

**StreamManager:**

```
StreamManager:
    stream_batch(batch, dp_assignments) -> None
```

**Streaming Protocol:**
1. Split batch for DP replicas
2. For each DP replica:
   - Split into micro-batches
   - Send micro-batches to PP Stage 0 worker
3. Wait for acknowledgment

**Data Transfer:**
- Serialize tensors with torch.save or safetensors
- Compress if beneficial (based on tensor size)
- Use streaming gRPC for large batches

**Design Choice:**
- User's process is the data source
- Workers don't access user's filesystem
- Data flows: User → Stage 0 → Stage 1 → ... → Stage N

### D9.7: Checkpoint State (`state.py`)

**DataLoaderState:**

```
DataLoaderState:
    epoch: int
    batch_index: int
    file_index: int
    sample_offset: int
    rng_state: bytes           # For shuffle reproducibility
```

**State Management:**

```
# Save position
state = data_loader.state_dict()

# Restore position
data_loader.load_state_dict(state)
```

**Integration with Checkpointing:**
```
# In checkpoint save
ds.save_checkpoint(
    model,
    optimizer,
    data_loader=data_loader,  # Optional
    path="checkpoint/",
)

# In checkpoint load
ds.load_checkpoint(
    model,
    optimizer,
    data_loader=data_loader,  # Restored to correct position
    path="checkpoint/",
)
```

**Design Choice:**
- Data position is optional in checkpoints
- Without it, training resumes from epoch start
- Useful for long training runs

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Pre-processed Data** | No transforms; data ready to consume |
| **User-Side Data Pipeline** | Runs on user's process, streams to workers |
| **Global Batch = Optimization Unit** | Clear batch semantics |
| **User Owns Training Loop** | Standard iteration pattern |

---

## Dependencies

- **External:** torch, numpy (for .npy support)
- **Internal:**
  - Plan 03 (comm for streaming)
  - Plan 06 (nn/distributed_model for DP config)

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     USER'S PROCESS                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────┐                                            │
│  │ FileSource  │  Reads files: data_000.pt, data_001.pt, ...│
│  │ (local fs)  │                                            │
│  └──────┬──────┘                                            │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ Prefetch    │  Background threads load ahead             │
│  │ Queue       │  [B1][B2][B3][B4]                          │
│  └──────┬──────┘                                            │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ DataLoader  │  Yields: for batch in data_loader:         │
│  │             │                                            │
│  └──────┬──────┘                                            │
│         │                                                    │
│         ▼ model.forward_backward(batch)                     │
│  ┌─────────────┐                                            │
│  │ Batch       │  Split: DP shards → micro-batches          │
│  │ Splitter    │                                            │
│  └──────┬──────┘                                            │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────┐                                            │
│  │ Stream      │  Send to workers via gRPC                  │
│  │ Manager     │                                            │
│  └──────┬──────┘                                            │
│         │                                                    │
└─────────┼────────────────────────────────────────────────────┘
          │
          │  Network
          │
          ▼
    ┌───────────┐   ┌───────────┐   ┌───────────┐
    │ Stage 0   │   │ Stage 0   │   │ Stage 0   │
    │ DP Rep 0  │   │ DP Rep 1  │   │ DP Rep N  │
    └───────────┘   └───────────┘   └───────────┘
```

---

## Error Handling

- `DataError` for file read failures
- Skip corrupt files with warning (optional)
- Clear error messages with file path and position
- Graceful handling of end-of-data

---

## Testing Strategy

1. **Unit Tests:**
   - FileSource iteration
   - Prefetch queue behavior
   - Batch splitting correctness
   - State save/restore

2. **Integration Tests:**
   - Full DataLoader iteration
   - Streaming to mock workers
   - Checkpoint round-trip

3. **Performance Tests:**
   - Prefetch latency hiding
   - Streaming throughput
   - Memory usage under load

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Stream micro-batches from the user process into Stage 0 sandbox workers over real gRPC and validate ordering + acknowledgments.
2. Backpressure scenario: shape the network (or slow Stage 0) and validate streaming remains correct under delay (no corruption, clear timeouts).
3. Fault scenario: stop Stage 0 mid-stream and validate the error surface is clear (full retry/recovery behavior lands with Plan 17).

---

## Open Source Considerations

- Document data format requirements
- Examples with common datasets (WikiText, OpenWebText)
- Tools for data preprocessing
- Performance tuning guide

---

## Success Criteria

1. DataLoader iterates correctly through data
2. Prefetching hides I/O latency effectively
3. Batch splitting is correct for all DP/micro-batch configs
4. Streaming to workers works reliably
5. Checkpoint/resume maintains data position

