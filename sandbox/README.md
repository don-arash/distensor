# Sandbox Mesh Emulator

Docker-based mesh emulator for 4D parallelism integration testing. Provides a coordinator + 8 workers with full gRPC services, P2P communication, network shaping, observability, and data pipeline integration.

**Architecture:** The sandbox uses production `distensor` modules:
- **Coordinator** → Wraps `distensor.hub.Hub` for node registry, job management, and sync coordination
- **Workers** → Wraps `distensor.node.Node` for compute services, P2P, and model shard execution

**Communication:** All sandbox components use `distensor.comm` for managed gRPC connections with automatic retry logic. See `distensor/comm/README.md` for the client API.

**Authentication:** Optional API key authentication (disabled by default for open-source use). See [Authentication](#authentication) section.

## Quick Start

```bash
# Start coordinator + 8 workers (2 DP x 2 TP x 2 PP)
make sandbox-up

# View logs
make sandbox-logs

# Run sync integration tests
make sandbox-test

# Run ALL tests (including mesh integration & network shaping)
SANDBOX_RUNNING=1 make sandbox-test

# Show observer demo (visualize sync operations)
make sandbox-demo

# Stop
make sandbox-down
```

### CLI Entry Points

After installing distensor, you can run hub and node directly:

```bash
# Start a hub (coordinator)
distensor-hub --port 50051 --no-auth

# Start a node (worker)
distensor-node --hub localhost:50051 --port 50052 --p2p-port 50053

# With authentication
distensor-hub --port 50051
distensor-node --hub localhost:50051 --api-key dst_test_xxx...
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Docker Compose                               │
│  ┌───────────────────────┐  ┌─────────────────────────────────┐ │
│  │ Coordinator Container │  │      8 Worker Containers        │ │
│  │                       │  │                                 │ │
│  │  distensor.hub.Hub    │  │  distensor.node.Node            │ │
│  │  ├─ NodeRegistry      │◄─│  ├─ ComputeServiceImpl          │ │
│  │  ├─ JobRegistry       │  │  ├─ P2PServiceImpl              │ │
│  │  ├─ SyncService       │  │  ├─ TensorBuffer                │ │
│  │  ├─ CheckpointService │  │  ├─ ComputeBackend (CPU/CUDA)   │ │
│  │  └─ HubAuthInterceptor│  │  └─ ModelShard                  │ │
│  │      (optional)       │  │                                 │ │
│  └───────────────────────┘  └─────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
         ▲
         │ distensor.comm (ClientManager + Credentials)
    ┌────┴─────┐
    │ Harness  │ ◄─── SyncTestHarness (uses SyncClient)
    │ Training │ ◄─── TrainingHarness (uses WorkerClient, P2PClient)
    │ Observer │ ◄─── SyncObserver
    └──────────┘
```

### Integration with distensor Modules

| Sandbox Component | Uses | Production Module |
|-------------------|------|-------------------|
| `CoordinatorServer` | wraps | `distensor.hub.Hub` |
| `WorkerServer` | wraps | `distensor.node.Node` |
| Harness connections | uses | `distensor.comm.ClientManager` |
| Auth (when enabled) | uses | `distensor.auth.Credentials` |

## Worker Grid (2x2x2)

```
PP Stage 0          PP Stage 1
┌─────┬─────┐      ┌─────┬─────┐
│ w0  │ w1  │ ──►  │ w2  │ w3  │   DP Rank 0
│tp=0 │tp=1 │      │tp=0 │tp=1 │
├─────┼─────┤      ├─────┼─────┤
│ w4  │ w5  │ ──►  │ w6  │ w7  │   DP Rank 1
│tp=0 │tp=1 │      │tp=0 │tp=1 │
└─────┴─────┘      └─────┴─────┘

TP groups (horizontal within stage): {w0,w1}, {w4,w5}, {w2,w3}, {w6,w7}
PP transfers (arrows): Stage 0 → Stage 1
DP groups (vertical across stages): {w0,w2,w4,w6}, {w1,w3,w5,w7}
```

## Directory Structure

```
sandbox/
├── coordinator/
│   ├── server.py            # CoordinatorServer wrapping distensor.hub.Hub
│   ├── sync_service.py      # SyncService for 4D topology
│   ├── mesh_service.py      # MeshService + WorkerRegistry
│   ├── job_service.py       # JobService
│   ├── training_service.py  # TrainingService (real computation)
│   └── checkpoint_service.py# CheckpointService
├── worker/
│   ├── server.py            # WorkerServer wrapping distensor.node.Node
│   └── model_shard.py       # ModelShard for holding nn.Module chunks
├── harness.py               # Base test orchestration API (with auth_enabled)
├── sync_harness.py          # 4D sync test orchestration
├── training_harness.py      # Full distributed training orchestration
├── checkpoint_harness.py    # Checkpoint save/load testing
├── data_harness.py          # Data pipeline test utilities
├── weights_harness.py       # Weight distribution testing
├── sync_observer.py         # Sync event observability
├── network.py               # Network shaping (tc/iptables)
├── docker-compose.yml       # 8 workers (2x2x2) with auth env vars
├── Dockerfile.coordinator   # Uses distensor.hub entry point
└── Dockerfile.worker        # Uses distensor.node entry point
```

## Python Harness API

The harnesses use `distensor.comm.ClientManager` for all gRPC communication with automatic retry and managed channel lifecycle.

```python
from sandbox.sync_harness import SyncTestHarness

with SyncTestHarness() as harness:
    # Set up 4D topology (uses SyncClient internally)
    topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
    
    # Get worker groups
    tp_group = harness.get_tp_group(dp_rank=0, pp_stage=0)
    dp_group = harness.get_dp_group(tp_rank=0, pp_stage=0)
    
    # Simulate sync operations
    harness.simulate_forward_pass(micro_batch_id=0)
    harness.simulate_backward_pass(micro_batch_id=0)
    harness.simulate_dp_sync()
    
    # Fault injection
    harness.kill_worker(0)
    harness.restart_worker(0)
    
    # Network shaping
    harness.add_latency("worker_0", 50)  # 50ms latency
    harness.partition_network([["worker_0"], ["worker_1"]])
    harness.heal_network()
```

## Training Harness API

The `TrainingHarness` extends `SyncTestHarness` to provide **full distributed training** across the Docker mesh with real computation on workers.

Uses `distensor.comm.WorkerClient` and `P2PClient` for worker communication with automatic retry logic.

```python
from sandbox.training_harness import TrainingHarness, TrainStepResult
from distensor.nn import DistributedModel, StageMapping
from distensor.optim import DistributedOptimizer
import torch

with TrainingHarness() as harness:
    # Set up 4D topology
    topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
    
    # Create model with StageMapping for pipeline parallelism
    # StageMapping defines which layers belong to each PP stage
    stage_mapping = StageMapping(num_stages=2, layer_assignments={...})
    model = DistributedModel(base_model, parallel_config, stage_mapping)
    optimizer = DistributedOptimizer(
        torch.optim.Adam(model.parameters(), lr=1e-4),
        model,
    )
    
    # Distribute model shards to workers
    shard_info = harness.load_model(model)
    print(f"Loaded {len(shard_info)} shards to workers")
    
    # Training loop
    losses = []
    for epoch in range(10):
        result: TrainStepResult = harness.train_step(
            model=model,
            optimizer=optimizer,
            batch=batch,
            labels=labels,
        )
        losses.append(result.loss)
        print(f"Epoch {epoch}: loss={result.loss:.4f} grad_norm={result.grad_norm:.4f}")
    
    # Verify loss decreased
    assert harness.verify_loss_decreases()
    print(harness.get_loss_summary())
```

### Training Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                      TrainingHarness                            │
│  Uses: WorkerClient (load shards, commands), P2PClient (sync)  │
│  1. load_model() - Extract stage modules via StageMapping      │
│     and distribute to workers by PP stage                      │
│  2. train_step() - Orchestrate forward/backward across mesh    │
│     - Forward: Stage 0 → Stage N (activations)                 │
│     - Loss: Computed locally in harness from final output      │
│     - Backward: Stage N → Stage 0 (gradients via grad_output)  │
│  3. verify_loss_decreases() - Validate training progress       │
└─────────────────────────────────────────────────────────────────┘
                               │ ClientManager per worker
        ┌──────────────────────┴─────────────────────┐
        ▼                                            ▼
┌───────────────────┐                      ┌───────────────────┐
│  Workers Stage 0  │                      │  Workers Stage 1  │
│  LoadShardRequest │◄────P2P Tensors────► │  LoadShardRequest │
│  (stage modules)  │     (forward/back)   │  (stage modules)  │
│  ExecuteCommand   │                      │  ExecuteCommand   │
└───────────────────┘                      └───────────────────┘
```

### What Happens in `train_step()`

1. **Zero Gradients**: Calls `optimizer.zero_grad()`
2. **Forward Pass**: Sends input through pipeline stages via gRPC
   - Stage 0 workers compute and send activations to Stage 1
   - Each stage receives activations from the previous stage
   - Final stage output is returned to the harness
3. **Loss Computation**: Harness computes loss locally from final stage output
   - Workers don't receive labels; loss is computed in the harness
   - `grad_output` is computed via `loss.backward()` and serialized
4. **Backward Pass**: Sends gradients back through stages (reverse order)
   - Harness sends `grad_output` to final stage to initiate backward
   - Each stage computes local gradients and sends `grad_input` to previous stage
   - Stage 0 completes the backward pass
5. **Gradient Sync**: DP AllReduce across replicas
6. **Optimizer Step**: `optimizer.step()` with synchronized gradients

### TrainStepResult Fields

| Field | Type | Description |
|-------|------|-------------|
| `loss` | float | Computed loss value |
| `grad_norm` | float | Gradient norm before clipping |
| `forward_ms` | float | Forward pass time (ms) |
| `backward_ms` | float | Backward pass time (ms) |
| `sync_ms` | float | Gradient sync time (ms) |
| `step_ms` | float | Optimizer step time (ms) |
| `step` | int | Current training step |
| `used_workers` | list | Workers that participated |

## Data Pipeline Integration

The sandbox integrates with the `distensor.data` module for user-side data loading and streaming to workers.

### DataHarness API

```python
from sandbox.data_harness import DataHarness, TestDataConfig, DataHarnessConfig

# Configure test data
data_config = TestDataConfig(
    num_samples=1000,
    sequence_length=32,
    vocab_size=1000,
    num_files=4,
    file_format="pt",  # or "safetensors", "npy", "jsonl"
)

# Configure data loading
harness_config = DataHarnessConfig(
    global_batch_size=64,
    micro_batch_size=8,
    prefetch_batches=4,
    shuffle=True,
)

with DataHarness(data_config, harness_config) as harness:
    # Generate test data files
    data_dir = harness.generate_test_data()
    
    # Create DataLoader with topology-aware configuration
    loader = harness.create_loader(data_dir, parallel_config)
    
    # Train with DataLoader
    for batch in loader:
        result = training_harness.train_step(model, optimizer, batch["input_ids"], batch["labels"])
```

### Using DataLoader with TrainingHarness

```python
from sandbox.training_harness import TrainingHarness
from sandbox.data_harness import DataHarness

with TrainingHarness() as training_harness:
    topology = training_harness.setup_4d_topology(dp=2, tp=2, pp=2)
    training_harness.load_model(model)
    
    with DataHarness() as data_harness:
        # Generate test data
        data_dir = data_harness.generate_test_data()
        
        # Create DataLoader (automatically configures for topology)
        loader = training_harness.create_data_loader(data_dir)
        
        # Train for one epoch using DataLoader
        results = training_harness.train_epoch(model, optimizer, loader)
        
        # Or with explicit streaming to workers
        results = training_harness.train_epoch_with_streaming(model, optimizer, loader)
```

### Data Flow with Streaming

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          USER'S PROCESS                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐            │
│  │  FileSource  │────▶│ PrefetchQueue│────▶│  DataLoader  │            │
│  │  (.pt files) │     │  (async I/O) │     │              │            │
│  └──────────────┘     └──────────────┘     └──────┬───────┘            │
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
                              │   worker_0, worker_1, worker_4, │
                              │   worker_5 (in 2x2x2 topology)  │
                              └─────────────────────────────────┘
```

### InMemoryDataSource (for Testing)

For unit tests without file I/O:

```python
from sandbox.data_harness import InMemoryDataSource

# Create in-memory source
source = InMemoryDataSource(num_samples=100, seq_len=32, vocab_size=1000)

# Use directly
for sample in source:
    print(sample["input_ids"].shape)  # torch.Size([32])

# Or with DataLoader
loader = training_harness.create_data_loader(source)
```

### Supported Data Formats

| Format | Extension | Description |
|--------|-----------|-------------|
| PyTorch | `.pt`, `.pth` | `torch.save()` format (default) |
| Safetensors | `.safetensors` | HuggingFace safetensors |
| NumPy | `.npy` | NumPy arrays |
| JSONL | `.jsonl` | JSON lines (tokenized text) |

### Extending the Data Pipeline

See `distensor/data/README.md` for:
- Custom DataSource implementations (S3, GCS, etc.)
- Custom serialization formats (Parquet, Arrow)
- Custom streaming backends (ZeroMQ, Redis)
- Performance optimization tips

## SyncObserver for Metrics

```python
from sandbox.sync_observer import SyncObserver

observer = SyncObserver()

# Observe events
for event in sync_events:
    observer.observe(event)

# Get summary
summary = observer.get_summary()
print(f"Total events: {summary['total_events']}")
print(f"Throughput: {summary['throughput_mbps']:.2f} Mbps")

# Print visual timeline of operations
observer.print_timeline()

# Print dataflow showing from → to
observer.print_dataflow()

# Print operations for a specific worker
observer.print_worker_view("worker_0")

# Export to JSON
observer.export_json("sync_report.json")
```

**Example Output - Timeline:**
```
================================================================================
SYNC OPERATION TIMELINE
================================================================================
      TIME │       OP        │           FLOW            │       SIZE │      DUR
--------------------------------------------------------------------------------
    0.000s │ → PP Send       │ [0.0.0] → [0.0.1]         │     1.0KB │   1.2ms
    0.002s │ → TP AllReduce  │ [worker_0, worker_1]      │     2.0KB │   0.8ms
    0.005s │ ← PP Send       │ [0.0.1] → [0.0.0]         │     1.0KB │   1.1ms
    0.010s │ ↔ DP AllReduce  │ [worker_0, worker_4]      │     4.0KB │   2.3ms
================================================================================
```

**Example Output - Dataflow:**
```
================================================================================
DATAFLOW VISUALIZATION
================================================================================

▶ FORWARD PASS:
  PP Send:
    [0.0.0] → [0.0.1]                     1.0KB (1.2ms)
    [0.1.0] → [0.1.1]                     1.0KB (1.3ms)
  TP AllReduce:
    [worker_0, worker_1]                  2.0KB (0.8ms)

◀ BACKWARD PASS:
  PP Send:
    [0.0.1] → [0.0.0]                     1.0KB (1.1ms)
  TP AllReduce:
    [worker_2, worker_3]                  2.0KB (0.9ms)

↔ DP GRADIENT SYNC:
  DP AllReduce:
    [worker_0, worker_4]                  4.0KB (2.3ms)
================================================================================
```

## Dataflow: Forward, Backward, and Sync

### Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Training Iteration Dataflow                          │
│                                                                              │
│  ┌─────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐  │
│  │  Input  │───►│   Forward   │───►│  Backward   │───►│    DP Sync       │  │
│  │  Data   │    │    Pass     │    │    Pass     │    │  (AllReduce)     │  │
│  └─────────┘    └─────────────┘    └─────────────┘    └──────────────────┘  │
│       │               │                  │                    │             │
│       ▼               ▼                  ▼                    ▼             │
│  TensorBuffer    PP Transfer +      PP Transfer +      DP AllReduce         │
│                  TP AllReduce       TP AllReduce       across replicas      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Forward Pass Flow (Stage 0 → Stage 1)

```
  Stage 0 Workers              Stage 1 Workers
  ┌─────────────┐              ┌─────────────┐
  │   Worker 0  │──────────────│   Worker 2  │
  │  (tp=0)     │  PP Transfer │  (tp=0)     │
  │             │  activation  │             │
  └──────┬──────┘              └──────┬──────┘
         │ TP AllReduce               │ TP AllReduce
  ┌──────┴──────┐              ┌──────┴──────┐
  │   Worker 1  │──────────────│   Worker 3  │
  │  (tp=1)     │  PP Transfer │  (tp=1)     │
  └─────────────┘              └─────────────┘
```

### Backward Pass Flow (Stage 1 → Stage 0)

```
  Stage 1 Workers              Stage 0 Workers
  ┌─────────────┐              ┌─────────────┐
  │   Worker 2  │──────────────│   Worker 0  │
  │  (tp=0)     │  PP Transfer │  (tp=0)     │
  │             │  gradient    │             │
  └──────┬──────┘              └──────┬──────┘
         │ TP AllReduce               │ TP AllReduce
  ┌──────┴──────┐              ┌──────┴──────┐
  │   Worker 3  │──────────────│   Worker 1  │
  │  (tp=1)     │  PP Transfer │  (tp=1)     │
  └─────────────┘              └─────────────┘
```

### DP Gradient Sync (AllReduce)

```
  DP Rank 0           DP Rank 1
  ┌─────────┐        ┌─────────┐
  │Worker 0 │◄──────►│Worker 4 │  DP Group (tp=0, pp=0)
  └─────────┘        └─────────┘
                 ▲
                 │ Ring AllReduce
                 ▼
  ┌─────────┐        ┌─────────┐
  │Worker 1 │◄──────►│Worker 5 │  DP Group (tp=1, pp=0)
  └─────────┘        └─────────┘
```

## Weight Distribution Integration

The sandbox integrates with `distensor.weights` for efficient loading of large models (70B+) directly to workers. Each worker downloads only the shards it needs based on PP/TP rank.

### Loading from WeightsSource

```python
from distensor.weights import HuggingFaceSource, LocalSource
from sandbox.training_harness import TrainingHarness

with TrainingHarness() as harness:
    topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
    
    # Load from HuggingFace (workers download directly)
    source = HuggingFaceSource("meta-llama/Llama-3-8B")
    shards = harness.load_model_from_source(
        source=source,
        model=model_structure,  # Model structure (no weights)
        num_layers=32,
    )
    
    # Or load from local pre-sharded weights
    source = LocalSource(path="/path/to/sharded/weights")
    shards = harness.load_model_from_source(
        source=source,
        model=model_structure,
        num_layers=32,
    )
    
    # Check distribution status
    summary = harness.get_weight_distribution_summary()
    print(f"Distributed {summary['total_bytes'] / 1e9:.1f} GB to {len(summary['workers'])} workers")
```

### WeightsHarness for Testing

```python
from sandbox.weights_harness import WeightsHarness, TestModelConfig

# Create test weights with known configuration
harness = WeightsHarness()
model = harness.create_test_model(TestModelConfig(
    hidden_size=256,
    num_layers=8,
    vocab_size=32000,
))

# Prepare pre-sharded weights
source = harness.prepare_weights(
    model=model,
    tp_degree=2,
    pp_degree=2,
    pre_shard=True,
)

# Verify distribution
result = harness.verify_distribution()
print(f"Verified {result.workers_verified}/{result.total_workers} workers")
```

### Weight Distribution Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        WeightsSource                                      │
│  (HuggingFace, S3, GCS, Local, disTensor Cache)                          │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     TrainingHarness                                       │
│  load_model_from_source():                                               │
│  1. Check if source supports pre-sharding                                │
│  2. Pre-shard if needed (create shard files)                            │
│  3. For each worker by PP/TP rank:                                      │
│     - Create WeightLoader with rank config                              │
│     - Load and shard weights                                            │
│     - Send to worker via gRPC                                           │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐      ┌───────────────┐      ┌───────────────┐
│  Worker 0     │      │  Worker 1     │      │  Worker N     │
│  pp=0, tp=0   │      │  pp=0, tp=1   │      │  pp=1, tp=1   │
│  Shard 0.0    │      │  Shard 0.1    │      │  Shard 1.1    │
└───────────────┘      └───────────────┘      └───────────────┘
```

### Supported Weight Sources

| Source | Description | Auth Required |
|--------|-------------|---------------|
| `HuggingFaceSource` | HuggingFace Hub models | Token for gated models |
| `S3Source` | S3 bucket weights | AWS credentials |
| `GCSSource` | GCS bucket weights | GCP credentials |
| `LocalSource` | Local filesystem | None |
| `DisTensorSource` | disTensor cache | API key |

## Checkpoint Integration

The sandbox supports distributed checkpoint save/load operations, allowing training state to be persisted and restored across workers.

### CheckpointHarness API

```python
from sandbox.checkpoint_harness import CheckpointHarness, verify_checkpoint

# Using directly
with CheckpointHarness() as harness:
    # Save checkpoint
    manifest, verification = harness.save_distributed_checkpoint(
        model=dist_model,
        optimizer=optimizer,
        name="epoch_10",
        extra_metadata={"loss": "0.5"},
    )
    print(f"Saved {manifest.num_shards} shards")
    
    # Load checkpoint into fresh model
    extra, verification = harness.load_distributed_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        name="epoch_10",
    )
    print(f"Restored from step {extra.get('current_step', 0)}")

# Verify checkpoint integrity
result = verify_checkpoint("/path/to/checkpoint", expect_optimizer=True)
if result.success:
    print(f"Valid checkpoint with {result.total_size_bytes} bytes")
```

### TrainingHarness Integration

Checkpoint operations are available directly from `TrainingHarness`:

```python
from sandbox.training_harness import TrainingHarness

with TrainingHarness() as harness:
    topology = harness.setup_4d_topology(dp=2, tp=2, pp=2)
    harness.load_model(model)
    
    # Train for some steps
    for _ in range(100):
        harness.train_step(model, optimizer, batch, labels)
    
    # Save checkpoint
    manifest = harness.save_checkpoint(
        model=model,
        optimizer=optimizer,
        path="/checkpoints/step_100",
        extra_metadata={"accuracy": "0.85"},
    )
    
    # Later: restore checkpoint
    metadata = harness.load_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        path="/checkpoints/step_100",
    )
    print(f"Restored to step {harness.current_step}")
```

### Checkpoint Structure

```
checkpoint_step_100/
├── manifest.json              # Manifest with all shard info
├── model/
│   ├── pp0_tp0.safetensors   # Model shard (stage 0, TP rank 0)
│   ├── pp0_tp1.safetensors   # Model shard (stage 0, TP rank 1)
│   ├── pp1_tp0.safetensors   # Model shard (stage 1, TP rank 0)
│   └── pp1_tp1.safetensors   # Model shard (stage 1, TP rank 1)
└── optimizer/
    ├── pp0_tp0.pt            # Optimizer state (stage 0, TP rank 0)
    ├── pp0_tp1.pt
    ├── pp1_tp0.pt
    └── pp1_tp1.pt
```

### Checkpoint Features

| Feature | Description |
|---------|-------------|
| Atomic saves | Write-to-temp + rename ensures no partial checkpoints |
| Distributed coordination | All workers save shards in parallel |
| Checksum verification | SHA256 checksums validate shard integrity |
| HuggingFace export | Convert sharded checkpoint to single safetensors |
| Cloud storage | Save directly to S3 (`s3://`) or GCS (`gs://`) |
| Compression | Optional GZIP, LZ4, or ZSTD compression |

### Distributed Checkpoint Protocol

Workers implement checkpoint RPCs for coordinator-driven distributed saves:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      COORDINATOR                                         │
│  CheckpointService.SaveCheckpoint()                                     │
│       │                                                                 │
│       ├──► Phase 1: PrepareCheckpoint (all workers)                     │
│       │         Workers acknowledge readiness                           │
│       │                                                                 │
│       ├──► Phase 2: SaveCheckpointShard (parallel)                      │
│       │         Workers save model/optimizer to temp files              │
│       │                                                                 │
│       └──► Phase 3: FinalizeCheckpoint (commit/rollback)                │
│                 Success: rename temp → final, write manifest            │
│                 Failure: delete temp files                              │
└─────────────────────────────────────────────────────────────────────────┘
```

Worker RPCs (in `sandbox/worker/server.py`):
- `PrepareCheckpoint`: Acknowledge readiness, allocate temp directory
- `SaveCheckpointShard`: Save model/optimizer state to temp path
- `LoadCheckpointShard`: Load model/optimizer state from path
- `FinalizeCheckpoint`: Commit (rename temp) or rollback (delete temp)

### File Reference

| Component | File | Key Classes/Functions |
|-----------|------|----------------------|
| **Hub (Coordinator)** | | |
| Hub Server | `distensor/hub/server.py` | `Hub`, `HubConfig` |
| Node Registry | `distensor/hub/registry/nodes.py` | `NodeRegistry` |
| Hub Auth | `distensor/hub/services/auth.py` | `HubAuthInterceptor` |
| **Node (Worker)** | | |
| Node Server | `distensor/node/server.py` | `Node`, `NodeConfig` |
| Compute Service | `distensor/node/services/compute.py` | `ComputeServiceImpl` |
| P2P Service | `distensor/node/services/p2p.py` | `P2PServiceImpl` |
| Model Shard | `distensor/node/shard.py` | `ModelShard`, `ForwardResult` |
| Compute Backends | `distensor/node/compute/` | `CPUBackend`, `CUDABackend`, `MPSBackend` |
| **Communication** | | |
| Client Manager | `distensor/comm/grpc_client.py` | `ClientManager`, `ClientConfig` |
| Sync Client | `distensor/comm/grpc_client.py` | `SyncClient` (topology, events) |
| Worker Client | `distensor/comm/grpc_client.py` | `WorkerClient` (shards, commands, checkpoints) |
| P2P Client | `distensor/comm/grpc_client.py` | `P2PClient` (tensor transfers) |
| Credentials | `distensor/comm/security.py` | `Credentials`, `load_credentials()` |
| Retry Logic | `distensor/comm/retry.py` | `RetryConfig`, `retry_call()` |
| **Authentication** | | |
| API Key | `distensor/auth/api_key.py` | `APIKey`, `load_api_key()` |
| Interceptors | `distensor/auth/interceptor.py` | `create_auth_interceptors()` |
| **Sandbox** | | |
| Coordinator | `sandbox/coordinator/server.py` | `CoordinatorServer` (wraps Hub) |
| Worker | `sandbox/worker/server.py` | `WorkerServer` (wraps Node) |
| Base Harness | `sandbox/harness.py` | `MeshHarness`, `HarnessConfig` |
| Sync Harness | `sandbox/sync_harness.py` | `SyncTestHarness` |
| Training Harness | `sandbox/training_harness.py` | `TrainingHarness`, `save_checkpoint()`, `load_checkpoint()` |
| Checkpoint Harness | `sandbox/checkpoint_harness.py` | `CheckpointHarness`, `verify_checkpoint()` |
| Weights Harness | `sandbox/weights_harness.py` | `WeightsHarness`, `TestLLMModel` |
| Data Harness | `sandbox/data_harness.py` | `DataHarness`, `TestDataGenerator` |
| Observer | `sandbox/sync_observer.py` | `SyncObserver`, `SyncMetrics` |
| **Sync** | | |
| PP Transfer | `distensor/sync/pp_transfer.py` | `PPTransferExecutor` |
| TP AllReduce | `distensor/sync/tp_sync.py` | `TPSyncExecutor` |
| DP AllReduce | `distensor/sync/dp_sync.py` | `DPSyncExecutor` |
| Comm Backend | `distensor/sync/comm_backend.py` | `CommBackend` |
| **Data** | | |
| Data Source | `distensor/data/sources.py` | `DataSource`, `FileSource` |
| Data Loader | `distensor/data/loader.py` | `DataLoader` |
| Batch Splitting | `distensor/data/batching.py` | `BatchSplitter`, `collate_samples()` |
| Prefetching | `distensor/data/prefetch.py` | `PrefetchQueue` |
| Streaming | `distensor/data/streaming.py` | `StreamManager`, `LocalStreamManager` |
| **Weights** | | |
| Weight Sources | `distensor/weights/sources.py` | `WeightsSource`, `HuggingFaceSource` |
| Weight Loading | `distensor/weights/loader.py` | `WeightLoader`, `load_sharded_model()` |
| Weight Sharding | `distensor/weights/sharding.py` | `compute_tp_shards()`, `get_shard_spec()` |
| Shard Manifest | `distensor/weights/manifest.py` | `ShardManifest`, `ShardInfo` |
| Weight Cache | `distensor/weights/cache.py` | `LocalCache`, `ModelsAPI` |
| **Checkpoint** | | |
| Checkpoint Manager | `distensor/checkpoint/manager.py` | `CheckpointManager`, `CheckpointOptions` |
| Checkpoint Storage | `distensor/checkpoint/storage.py` | `StorageBackend`, `LocalStorage`, `S3Storage` |
| Checkpoint Manifest | `distensor/checkpoint/manifest.py` | `CheckpointManifest`, `ShardFileInfo` |
| Checkpoint Conversion | `distensor/checkpoint/conversion.py` | `convert_to_huggingface()`, `merge_shards()` |
| **Proto** | | |
| Proto Messages | `distensor/proto/sync.proto` | `P2PTensorTransfer`, `SyncEvent` |

## Integration Tests

### Sync Tests (`test_sync_integration.py`)

| Test Class | Coverage |
|------------|----------|
| `TopologyAssignmentTest` | 4D topology setup and worker positioning |
| `TPAllReduceTest` | Tensor parallel AllReduce operations |
| `PPTransferTest` | Pipeline parallel activation/gradient transfer |
| `DPGradientSyncTest` | Data parallel gradient synchronization |
| `Full4DTest` | Complete 2x2x2 forward/backward cycle |
| `SyncObserverTest` | Observer metrics and visualization |
| `NetworkConditionsTest` | Sync under latency and packet loss |

### Mesh Integration Tests (`test_mesh_integration.py`)

| Test Class | Coverage |
|------------|----------|
| `QueryMeshIntegrationTest` | `query_mesh()` against coordinator |
| `CheckAvailabilityIntegrationTest` | Feasibility with actual workers |
| `CacheIntegrationTest` | Cache behavior with real endpoint |
| `FeasibilityIntegrationTest` | `analyze_config_feasibility()` |
| `CostEstimationIntegrationTest` | `estimate_cost()` in sandbox |
| `FaultScenarioTest` | Mesh reflects worker changes |

### Network Shaping Tests (`test_network_shaping.py`)

| Test Class | Coverage |
|------------|----------|
| `NetworkConfigTest` | Network config defaults/custom |
| `NetworkShapingTest` | Add latency, packet loss, heal |
| `NetworkPartitionTest` | Network partition simulation |

### Training Harness Tests (`test_training_harness.py`)

| Test Class | Coverage |
|------------|----------|
| `ModelShardUnitTest` | ModelShard creation, serialization, forward/backward |
| `LocalTrainingTest` | Local training with Adam/SGD, loss verification |
| `TrainingHarnessSimulatedTest` | Simulated distributed training pattern |
| `TrainingHarnessIntegrationTest` | Full distributed training across Docker mesh |

### Weight Distribution Tests (`test_weights_harness.py`)

| Test Class | Coverage |
|------------|----------|
| `TestModelCreationTest` | Test model creation with deterministic weights |
| `ShardedWeightsTest` | Pre-sharding and shard manifest creation |
| `WeightLoaderTest` | Loading sharded weights into model |
| `WeightDistributionTest` | Distributing weights to workers by PP/TP rank |
| `WeightsSourceIntegrationTest` | Loading from various weight sources |

### Checkpoint Tests (`test_checkpoint_harness.py`)

| Test Class | Coverage |
|------------|----------|
| `SimpleTestModelTest` | Test model initialization and forward pass |
| `CreateTestDistributedModelTest` | Distributed model/optimizer creation |
| `VerifyCheckpointTest` | Checkpoint verification with valid/invalid data |
| `CompareModelWeightsTest` | Model weight comparison utilities |
| `CheckpointHarnessTest` | Save/load roundtrip with integrity verification |
| `IntegrationTestsTest` | Full integration test suite execution |
| `DistributedCheckpointIntegrationTest` | Worker RPCs (PrepareCheckpoint, SaveCheckpointShard) |
| `CoordinatorCheckpointServiceTest` | Coordinator checkpoint orchestration |

**Note:** `DistributedCheckpointIntegrationTest` and `CoordinatorCheckpointServiceTest` require `SANDBOX_RUNNING=1`.

### Auth Integration Tests (`test_auth_integration.py`)

| Test Class | Coverage |
|------------|----------|
| `TestHarnessAuthConfig` | Auth config defaults and enabling |
| `TestHubAuthConfig` | Hub auth_required configuration |
| `TestWorkerAuthConfig` | Worker API key acceptance |
| `TestAPIKeyParsing` | API key format validation |
| `TestNodeWithAuth` | Node credentials loading |
| `TestAuthWithDockerSandbox` | End-to-end auth with Docker (requires `SANDBOX_RUNNING=1`) |

### Running Tests

```bash
# Run all tests (sync tests run, others skipped by default)
make sandbox-test

# Run mesh integration + network shaping tests too
SANDBOX_RUNNING=1 make sandbox-test
```

## Worker Ports

Each worker exposes two ports:
- **Worker port (50052)**: Standard WorkerService
- **P2P port (50053)**: Direct worker-to-worker communication

Host port mapping:
- Worker 0: 50060 (worker), 50070 (P2P)
- Worker 1: 50061 (worker), 50071 (P2P)
- ... and so on

## Authentication

The sandbox supports optional API key authentication, disabled by default for open-source use.

### Enabling Auth in Harness

```python
from sandbox.harness import HarnessConfig, MeshHarness
from sandbox.sync_harness import SyncHarnessConfig, SyncTestHarness

# Enable auth in config
config = HarnessConfig(
    auth_enabled=True,
    api_key="dst_test_abcdefghijklmnopqrstuvwxyz012345",
)

# Harnesses will pass auth env vars to Docker and use credentials in clients
with MeshHarness(config) as harness:
    harness.up()  # Starts with DISTENSOR_AUTH_ENABLED=1
```

### API Key Format

Valid API keys follow the pattern: `dst_<type>_<32 alphanumeric chars>`

| Type | Usage |
|------|-------|
| `dst_live_...` | Production keys |
| `dst_test_...` | Test/sandbox keys |
| `dst_dev_...` | Development keys |

### Running with Auth via Docker Compose

```bash
# Start with auth enabled
DISTENSOR_AUTH_ENABLED=1 DISTENSOR_API_KEY=dst_test_xxx... docker compose up

# Or via harness
DISTENSOR_AUTH_ENABLED=1 DISTENSOR_API_KEY=dst_test_xxx... make sandbox-up
```

### Auth Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                      With Auth Enabled                           │
│                                                                 │
│  Harness                 Coordinator                Workers     │
│  ┌──────┐               ┌──────────┐              ┌─────────┐  │
│  │Config│─api_key──────►│Hub       │◄─api_key────│Node     │  │
│  │      │               │+AuthInt  │              │+Creds   │  │
│  └──┬───┘               └────┬─────┘              └────┬────┘  │
│     │                        │                         │       │
│     │ ClientManager          │ validate                │       │
│     │ +Credentials           │ API key                 │       │
│     └────────────────────────┴─────────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SKIP_DOCKER_TESTS` | `1` | Set to `0` to run Docker-dependent tests |
| `GPU_TYPE` | `A100` | Simulated GPU type for workers |
| `GPU_MEMORY_GB` | `40` | Simulated GPU memory |
| `COORDINATOR_ENDPOINT` | - | Worker → Coordinator connection |
| `DP_RANK`, `TP_RANK`, `PP_STAGE` | - | Worker's 4D position |
| `DISTENSOR_AUTH_ENABLED` | `0` | Set to `1` to enable authentication |
| `DISTENSOR_API_KEY` | - | API key for authentication (when enabled) |
