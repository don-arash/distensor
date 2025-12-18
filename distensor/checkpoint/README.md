# Checkpoint Module

The `distensor.checkpoint` module provides distributed checkpoint save and load functionality for 4D-parallel training. Checkpoints include model state, optimizer state, and training position (step, epoch, data loader state).

## Design Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       CHECKPOINT SAVE FLOW                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────┐     ┌────────────────────┐                        │
│  │ CheckpointManager│────▶│DistributedCheckpntr│                        │
│  │   save_checkpoint│     │   save_distributed │                        │
│  └──────────────────┘     └─────────┬──────────┘                        │
│                                     │                                    │
│          ┌──────────────────────────┼──────────────────────────┐        │
│          ▼                          ▼                          ▼        │
│   PrepareCheckpoint          SaveCheckpointShard         FinalizeCheckpoint
│   (all workers)              (parallel, atomic)          (commit/rollback)
│                                     │                                    │
└─────────────────────────────────────┼────────────────────────────────────┘
                                      │ Network (gRPC)
                                      ▼
              ┌─────────────────────────────────────────────┐
              │              WORKERS                         │
              │   ┌──────────┐  ┌──────────┐  ┌──────────┐  │
              │   │ Worker 0 │  │ Worker 1 │  │ Worker N │  │
              │   │ pp0_tp0  │  │ pp0_tp1  │  │ pp1_tp1  │  │
              │   └────┬─────┘  └────┬─────┘  └────┬─────┘  │
              │        │             │             │         │
              │        ▼             ▼             ▼         │
              │   ┌──────────────────────────────────────┐  │
              │   │         StorageBackend               │  │
              │   │   (LocalStorage / S3 / GCS)          │  │
              │   └──────────────────────────────────────┘  │
              └─────────────────────────────────────────────┘
```

## Core Components

### 1. Public API

The primary interface for checkpoint operations:

```python
from distensor.checkpoint import save_checkpoint, load_checkpoint

# Save checkpoint
manifest = save_checkpoint(
    model=dist_model,
    optimizer=dist_optimizer,
    path="checkpoints/step_1000",      # Local, s3://, or gs://
    data_loader=loader,                 # Optional: save data position
    extra={"best_loss": 0.5},          # Optional: user metadata
)

# Load checkpoint
extra = load_checkpoint(
    model=dist_model,
    optimizer=dist_optimizer,
    path="checkpoints/step_1000",
    data_loader=loader,                 # Optional: restore data position
    strict=True,                        # Enforce key matching
)
print(extra["best_loss"])  # 0.5
```

### 2. CheckpointManager

High-level orchestrator that selects storage backend and coordinates operations:

```python
from distensor.checkpoint import CheckpointManager, CheckpointOptions

manager = CheckpointManager(
    worker_stubs=worker_stubs,          # gRPC connections to workers
    worker_positions=worker_positions,  # {worker_id: position}
    default_storage="local",
)

# Save with options
options = CheckpointOptions(
    save_optimizer_state=True,
    compression=CompressionType.LZ4,
    verify_checksum=True,
)
manifest = await manager.save_checkpoint(model, optimizer, path, options=options)

# List saved checkpoints
checkpoints = await manager.list_checkpoints("/checkpoints/")

# Delete old checkpoint
await manager.delete_checkpoint("/checkpoints/step_500")
```

### 3. DistributedCheckpointer

Handles worker coordination with 3-phase protocol for atomicity:

```python
from distensor.checkpoint import DistributedCheckpointer, create_checkpointer

checkpointer = create_checkpointer(
    worker_stubs=worker_stubs,
    worker_positions=worker_positions,
    storage=LocalStorage("/checkpoints"),
)

# Distributed save with worker coordination
result = await checkpointer.save_distributed(
    model=model,
    optimizer=optimizer,
    checkpoint_dir="step_1000",
    step=1000,
    worker_stubs=worker_stubs,
    worker_positions=worker_positions,
)

# Result includes per-worker status
for shard in result.shard_results:
    print(f"{shard.worker_id}: {shard.success}, {shard.size_bytes} bytes")
```

**3-Phase Protocol:**

1. **Prepare**: All workers acknowledge readiness
2. **Save**: Workers save shards atomically (write-to-temp + rename)
3. **Finalize**: Commit if all succeeded, rollback if any failed

### 4. StorageBackend

Abstract interface for checkpoint storage with local/cloud implementations:

```python
from distensor.checkpoint import StorageBackend, LocalStorage, S3Storage, GCSStorage

# Auto-detect from path
from distensor.checkpoint import get_storage_backend
storage = get_storage_backend("s3://bucket/checkpoints")  # Returns S3Storage

# Local filesystem
storage = LocalStorage(base_path="/checkpoints")
storage.write("step_100/model.safetensors", data)
data = storage.read("step_100/model.safetensors")

# S3
storage = S3Storage(
    bucket="my-checkpoints",
    prefix="training/run1",
    credentials={"aws_access_key_id": "...", "aws_secret_access_key": "..."},
)

# GCS
storage = GCSStorage(
    bucket="my-checkpoints",
    prefix="training/run1",
    credentials_path="/path/to/service-account.json",
)
```

**StorageBackend Interface:**

```python
class StorageBackend(ABC):
    def write(self, path: str, data: bytes) -> None: ...
    def write_atomic(self, path: str, data: bytes) -> None: ...  # Temp + rename
    def read(self, path: str) -> bytes: ...
    def list(self, prefix: str) -> list[str]: ...
    def exists(self, path: str) -> bool: ...
    def delete(self, path: str) -> None: ...
    def rename(self, src: str, dst: str) -> None: ...
```

### 5. CheckpointManifest

Metadata tracking all checkpoint contents:

```python
from distensor.checkpoint import CheckpointManifest, ShardFileInfo

# Loaded from manifest.json
manifest = CheckpointManifest.from_json(storage.read("step_100/manifest.json"))

print(f"Step: {manifest.step}")
print(f"Created: {manifest.created_at}")
print(f"Total size: {manifest.total_size_bytes / 1e9:.2f} GB")
print(f"Shards: {manifest.num_shards}")

# Access shard info
for shard in manifest.shard_files:
    print(f"  {shard.filename}: {shard.size_bytes} bytes (pp={shard.stage_id}, tp={shard.tp_rank})")

# Training state
print(f"Epoch: {manifest.training_state.epoch}")
print(f"Data position: {manifest.training_state.data_loader_state}")
```

**Manifest Structure:**

```python
@dataclass
class CheckpointManifest:
    step: int
    created_at: datetime
    model_info: ModelCheckpointInfo
    shard_files: list[ShardFileInfo]           # Model parameter shards
    optimizer_state_files: list[ShardFileInfo] # Optimizer state shards
    training_state: TrainingState              # Epoch, step, LR, data position
    metadata: dict[str, str]                   # User extra data
```

### 6. Format Conversion

Convert between disTensor sharded format and HuggingFace:

```python
from distensor.checkpoint import convert_to_huggingface, convert_from_huggingface

# Export sharded checkpoint to single HuggingFace-compatible file
convert_to_huggingface(
    checkpoint_path="/checkpoints/step_1000",
    output_path="/models/my_model.safetensors",
)

# Import HuggingFace model to sharded checkpoint
manifest = convert_from_huggingface(
    hf_path="/models/llama-7b.safetensors",
    output_path="/checkpoints/imported",
    tp_degree=2,
    pp_degree=2,
)
```

For partial operations:

```python
from distensor.checkpoint import merge_shards, split_checkpoint

# Merge shards into single file
merge_shards(
    shard_paths=["/ckpt/pp0_tp0.safetensors", "/ckpt/pp0_tp1.safetensors"],
    output_path="/ckpt/merged.safetensors",
)

# Split single file into shards
split_checkpoint(
    source_path="/ckpt/model.safetensors",
    output_dir="/ckpt/sharded",
    tp_degree=4,
    pp_degree=2,
)
```

---

## Checkpoint Structure

```
checkpoint_step_1000/
├── manifest.json                  # Metadata (required)
├── model/
│   ├── pp0_tp0.safetensors       # Stage 0, TP rank 0
│   ├── pp0_tp1.safetensors       # Stage 0, TP rank 1
│   ├── pp1_tp0.safetensors       # Stage 1, TP rank 0
│   └── pp1_tp1.safetensors       # Stage 1, TP rank 1
└── optimizer/
    ├── pp0_tp0.pt                # Optimizer state (same sharding)
    ├── pp0_tp1.pt
    ├── pp1_tp0.pt
    └── pp1_tp1.pt
```

**Shard Naming Convention:**

```
pp{pipeline_stage}_tp{tensor_rank}[_dp{data_rank}].{extension}

Examples:
- pp0_tp0.safetensors    # Pipeline stage 0, TP rank 0
- pp1_tp3.safetensors    # Pipeline stage 1, TP rank 3
- pp0_tp0_dp1.pt         # With DP rank (for non-replicated optimizer state)
```

---

## Atomicity & Fault Tolerance

Checkpoints are saved atomically using a 3-phase commit protocol:

```
Phase 1: PREPARE
  Coordinator → All Workers: PrepareCheckpoint(checkpoint_id)
  Workers → Coordinator: ready=True/False
  
  If any worker not ready → abort

Phase 2: SAVE
  Coordinator → All Workers: SaveCheckpointShard(checkpoint_id)
  Workers:
    1. Write to temp file: .tmp_{checkpoint_id}/shard.safetensors
    2. Compute checksum
    3. Report success + shard info
  
  If any worker fails → proceed to rollback

Phase 3: FINALIZE
  If all succeeded:
    Coordinator → All Workers: FinalizeCheckpoint(commit=True)
    Workers: rename .tmp_{id}/ → final path
    Coordinator: write manifest.json
  
  If any failed:
    Coordinator → All Workers: FinalizeCheckpoint(commit=False)
    Workers: delete .tmp_{id}/
```

**Guarantees:**

- No partial checkpoints (all-or-nothing)
- Temp files cleaned on failure
- Checksums verify data integrity
- Resume from last complete checkpoint

---

## Compression

```python
from distensor.checkpoint import CompressionType, CheckpointOptions

options = CheckpointOptions(
    compression=CompressionType.LZ4,  # Fast compression
    # Or: GZIP, ZSTD, NONE
)
manifest = save_checkpoint(model, optimizer, path, options=options)
```

| Type | Ratio | Speed | Use Case |
|------|-------|-------|----------|
| `NONE` | 1.0x | Fastest | Large models, fast storage |
| `LZ4` | ~1.5x | Very fast | Default, good balance |
| `GZIP` | ~2.0x | Moderate | Bandwidth-constrained |
| `ZSTD` | ~2.5x | Moderate | Best compression |

---

## Integration with Training

```python
from distensor import DistributedModel, DistributedOptimizer
from distensor.checkpoint import save_checkpoint, load_checkpoint
from distensor.data import DataLoader

# Setup
model = DistributedModel(base_model, parallel_config, stage_mapping)
optimizer = DistributedOptimizer(torch.optim.Adam(model.parameters()), model)
loader = DataLoader(source, global_batch_size=256, micro_batch_size=32)

# Training loop with checkpointing
for epoch in range(num_epochs):
    for step, batch in enumerate(loader):
        loss = model.forward_backward(batch)
        optimizer.step()
        
        # Periodic checkpoint
        if step % 1000 == 0:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                path=f"checkpoints/step_{step}",
                data_loader=loader,
                extra={"epoch": epoch, "loss": loss},
            )

# Resume from checkpoint
extra = load_checkpoint(
    model=model,
    optimizer=optimizer,
    path="checkpoints/step_5000",
    data_loader=loader,
)
print(f"Resuming from epoch {extra['epoch']}, loss {extra['loss']}")
```

---

## Testing

```bash
# Unit tests
uv run python -m unittest discover -t . -s tests/checkpoint -p 'test_*.py' -v

# Integration tests with sandbox
make sandbox-up
SANDBOX_RUNNING=1 python -m unittest tests.sandbox.test_checkpoint_harness -v
make sandbox-down
```

---

## Extension Points

### Custom Storage Backend

```python
from distensor.checkpoint.storage import StorageBackend

class RedisStorage(StorageBackend):
    """Store checkpoints in Redis for fast access."""
    
    def __init__(self, host: str, port: int = 6379, prefix: str = "ckpt:"):
        import redis
        self._client = redis.Redis(host=host, port=port)
        self._prefix = prefix
    
    def write(self, path: str, data: bytes) -> None:
        self._client.set(self._prefix + path, data)
    
    def read(self, path: str) -> bytes:
        data = self._client.get(self._prefix + path)
        if data is None:
            raise FileNotFoundError(path)
        return data
    
    def exists(self, path: str) -> bool:
        return self._client.exists(self._prefix + path) > 0
    
    def delete(self, path: str) -> None:
        self._client.delete(self._prefix + path)
    
    def list(self, prefix: str) -> list[str]:
        keys = self._client.keys(self._prefix + prefix + "*")
        return [k.decode().removeprefix(self._prefix) for k in keys]
    
    def rename(self, src: str, dst: str) -> None:
        self._client.rename(self._prefix + src, self._prefix + dst)
```

### Custom Shard Format

```python
from distensor.checkpoint.manifest import ShardFileInfo

class QuantizedShardFormat:
    """Save shards with quantization."""
    
    @staticmethod
    def save_shard(
        state_dict: dict[str, torch.Tensor],
        path: str,
        quantize_to: str = "int8",
    ) -> ShardFileInfo:
        import bitsandbytes as bnb
        
        quantized = {}
        for k, v in state_dict.items():
            if v.dtype in (torch.float32, torch.float16, torch.bfloat16):
                quantized[k] = bnb.nn.Int8Params(v)
            else:
                quantized[k] = v
        
        torch.save(quantized, path)
        
        return ShardFileInfo(
            filename=Path(path).name,
            size_bytes=Path(path).stat().st_size,
            checksum=compute_checksum(path),
            # ... other fields
        )
```

---

## Error Handling

All checkpoint errors raise `CheckpointError`:

```python
from distensor.core.exceptions import CheckpointError

try:
    load_checkpoint(model, optimizer, path)
except CheckpointError as e:
    print(f"Checkpoint failed: {e.message}")
    print(f"Details: {e.details}")
```

Common errors:

| Error | Cause |
|-------|-------|
| `Manifest not found` | Invalid checkpoint path |
| `Shard missing` | Incomplete/corrupted checkpoint |
| `Checksum mismatch` | Data corruption detected |
| `Key mismatch` | Model structure changed (with `strict=True`) |
| `Worker unreachable` | Network/worker failure during distributed save |
| `Storage access denied` | Missing credentials for S3/GCS |

---

## File Reference

| Component | File | Key Classes/Functions |
|-----------|------|----------------------|
| Public API | `__init__.py` | `save_checkpoint()`, `load_checkpoint()` |
| Manager | `manager.py` | `CheckpointManager`, `CheckpointOptions` |
| Distributed | `distributed.py` | `DistributedCheckpointer`, `save_distributed()` |
| Storage | `storage.py` | `StorageBackend`, `LocalStorage`, `S3Storage`, `GCSStorage` |
| Manifest | `manifest.py` | `CheckpointManifest`, `ShardFileInfo`, `TrainingState` |
| Conversion | `conversion.py` | `convert_to_huggingface()`, `merge_shards()` |

