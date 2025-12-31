# disTensor Data Pipeline

The `distensor.data` module provides robust data loading, batching, and serialization utilities designed for distributed training. It serves as the bridge between raw data storage and the disTensor training mesh.

## Design Philosophy

The data pipeline is built around three core principles:

1.  **User-Side Orchestration**: Data loading happens in the user's process (the "Driver"). This simplifies data management, access control, and preprocessing. The driver streams data to the worker mesh.
2.  **Global Batch Awareness**: The `DataLoader` operates on *global batches*. It manages the total throughput and automatically handles splitting for Data Parallel (DP) replicas and pipelined micro-batches.
3.  **Exact State Tracking**: All data sources and loaders are fully stateful. They track epoch, batch index, and file offsets to ensure perfect resume capability without data repetition or skipping.

## Architecture

Data flows from the Driver to the Worker Mesh in the following stages:

```mermaid
graph LR
    subgraph Driver [User Process]
        DS[DataSource] --> PQ[PrefetchQueue]
        PQ --> DL[DataLoader]
        DL --> BS[BatchSplitter]
        BS -- "Split for DP" --> DP_Batch[DP Shard]
        DP_Batch -- "Split for Pipeline" --> MicroBatch[Micro-Batch]
        MicroBatch -- "Serialize" --> Bytes
    end

    subgraph Mesh [Worker Cluster]
        Bytes -- "gRPC Stream" --> Stage0[Stage 0 Workers]
    end
```

## Core Components

### 1. DataLoader
A drop-in replacement for `torch.utils.data.DataLoader` optimized for distributed settings.

**Key Features:**
*   **Global Batching**: You define `global_batch_size`. The loader calculates `gradient_accumulation_steps` based on your `micro_batch_size` and `dp_degree`.
*   **Determinism**: Seeding and shuffling are strictly controlled for reproducibility.
*   **Checkpointing**: Implements `state_dict()` and `load_state_dict()` to save exact iteration position.

```python
from distensor.data import DataLoader, FileSource

loader = DataLoader(
    source=FileSource("/data/train"),
    global_batch_size=256,   # Total samples per optimizer step
    micro_batch_size=32,     # Samples per forward pass
    dp_degree=4,             # Number of data-parallel replicas
    num_workers=2            # Background I/O threads
)

# Iteration yields global batches (size 256)
for batch in loader:
    pass
```

### 2. Data Sources
The `DataSource` abstraction decouples loading logic from the iterator.

*   **`FileSource`**: High-performance reader for local/network-mounted files.
    *   Supports `.pt`, `.safetensors` (recommended), `.npy`, and `.jsonl`.
    *   Discovers files via glob patterns.
    *   Handles file-level shuffling.
*   **`SyntheticSource`**: Generates deterministic fake data for testing and benchmarking without I/O overhead.

### 3. Prefetching
The `PrefetchQueue` moves I/O operations to background threads. This ensures that the next batch is always ready in memory (and optionally pinned) when the training loop requests it, hiding disk latency.

### 4. Batch Operations (`distensor.data.batching`)
Utilities to manipulate batches before they reach the network:
*   `collate_samples`: Stacks individual samples into tensors, handling variable-length padding.
*   `BatchSplitter`:
    *   **DP Split**: Divides global batch into `dp_degree` shards.
    *   **Micro-Batch Split**: Divides DP shards into micro-batches for pipeline execution.

## Streaming & Transport

The "streaming" aspect of the data pipeline handles the reliable transfer of micro-batches from the driver to the worker mesh (specifically, the Stage 0 workers).

### 1. Serialization
Before transmission, tensors are serialized to bytes using standard PyTorch mechanisms (`torch.save`).
-   **Tensors**: Serialized individually to `io.BytesIO`.
-   **Dictionaries**: Support for `map<string, bytes>` allows sending named inputs (e.g., `input_ids`, `attention_mask`) in Phase 2, crucial for multimodal models.
-   **Compression**: Currently not implemented (bytes are sent raw), but the architecture supports adding LZ4/Zstandard at this layer.

### 2. Protocol
Data is encapsulated in the `ForwardMicrobatch` gRPC message:
-   **Activations**: The serialized tensor data.
-   **Metadata**: Shape, dtype, and size information.
-   **Routing**: Contains `source_stage` (driver = -1) and `target_stage` (0).
-   **Auxiliary**: Can carry `labels` and `loss_config` directly to the last stage if needed (though typically labels are sent to the last stage separately or via the pipeline).

### 3. StreamManager
The `distensor.data.StreamManager` is a utility class for managing these connections. While the high-level `Trainer` and `PipelineScheduler` handle this automatically using low-level primitives, `StreamManager` is exposed for users building custom training loops or "push-only" inference architectures.

```python
from distensor.data import StreamManager

# Manual streaming example
manager = StreamManager(worker_stubs={0: stub_0, 1: stub_1})
manager.stream_batch(batch, step=current_step)
```

## Downstream Usage

This module is the foundation for the `distensor.training` implementation:

1.  **`Trainer` Integration**:
    *   The `Trainer` iterates over the `DataLoader`.
    *   It uses `BatchSplitter` to slice the global batch for each Data Parallel replica.
    *   It then hands these slices to the `PipelineScheduler`.

2.  **Scheduler Integration**:
    *   The `PipelineScheduler` uses `distensor.data.streaming` primitives to serialize inputs.
    *   It routes specific splits to specific TP ranks (e.g., Stage 0 TP Rank 0 gets a slice, TP Rank 1 gets a slice).

## Production Implications

*   **Bandwidth**: Since data originates from a single driver process, network bandwidth can become a bottleneck at very high `dp_degree`. For massive scale, ensure the driver runs on a machine with high network throughput (e.g., within the same VPC/cluster).
*   **Latency**: The `PrefetchQueue` is critical. Set `prefetch_batches` high enough (e.g., 4-8) to absorb I/O jitter.
*   **State Management**: Always save the `DataLoader` state in your checkpoints. This guarantees that training resumes *exactly* where it left off, which is crucial for valid loss curves and debugging.

## Extension Points

### Adding a New Data Source
Implement `DataSource` and `DataSourceIterator`.

```python
class S3Source(DataSource):
    def __iter__(self): ...
    def state_dict(self): ...
```

## Example: Custom Training Loop

While `Trainer` handles this automatically, you can use these components manually:

```python
from distensor.data import DataLoader, FileSource, BatchSplitter

# 1. Setup
source = FileSource("./dataset", pattern="*.safetensors")
loader = DataLoader(source, global_batch_size=1024, micro_batch_size=16, dp_degree=8)
splitter = BatchSplitter()

# 2. Training Loop
for step, batch in enumerate(loader):
    # a. Split for Data Parallelism
    dp_shards = splitter.split_for_dp(batch, dp_degree=8)
    
    # b. Process each shard (e.g., send to different worker groups)
    for dp_rank, shard in enumerate(dp_shards):
        # c. Split into micro-batches for pipelining
        micro_batches = splitter.split_into_microbatches(shard, micro_batch_size=16)
        
        # ... execute pipeline ...
```
