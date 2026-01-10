# Plan 12: Checkpointing - Distributed Save & Load

## Overview

Implement distributed checkpoint management that coordinates saving and loading model state, optimizer state, and training position across all workers. Checkpoints must be efficient, resumable, and compatible with standard PyTorch formats where possible.

---

## Objectives

1. Implement distributed checkpoint save coordination
2. Handle checkpoint loading and worker assignment
3. Support multiple storage backends (local, S3, GCS)
4. Enable incremental/differential checkpoints
5. Maintain compatibility with HuggingFace format

---

## Deliverables

### D12.1: Checkpoint Module Structure

```
distensor/
└── checkpoint/
    ├── __init__.py           # Public exports: save_checkpoint, load_checkpoint
    ├── manager.py            # Checkpoint orchestration
    ├── distributed.py        # Distributed save/load logic
    ├── storage.py            # Storage backend abstraction
    ├── manifest.py           # Checkpoint manifest format
    └── conversion.py         # Format conversion utilities
```

### D12.2: Public API

**Save Checkpoint:**
```
ds.save_checkpoint(
    model: DistributedModel,
    optimizer: DistributedOptimizer,
    path: str,                          # Local path or cloud URL
    data_loader: Optional[DataLoader] = None,
    extra: Optional[Dict] = None,       # User metadata
)
```

**Load Checkpoint:**
```
ds.load_checkpoint(
    model: DistributedModel,
    optimizer: DistributedOptimizer,
    path: str,
    data_loader: Optional[DataLoader] = None,
) -> Dict  # Returns extra metadata
```

### D12.3: Checkpoint Structure

```
checkpoint/
├── manifest.json              # Metadata and file listing
├── model/
│   ├── pp0_tp0.safetensors   # Model shards by worker
│   ├── pp0_tp1.safetensors
│   └── ...
├── optimizer/
│   ├── pp0_tp0.pt            # Optimizer state shards
│   └── ...
├── training_state.json        # Step, LR, data position
└── extra.json                 # User metadata
```

### D12.4: Distributed Save Logic

**Coordination:**
1. Signal checkpoint start to all workers
2. Each worker saves its shards
3. Coordinator collects manifest
4. Verify all shards saved
5. Write manifest

**Atomicity:**
- Write to temporary location
- Rename on success
- Cleanup on failure

### D12.5: Storage Backends

**StorageBackend Abstract:**
```
StorageBackend:
    write(path, data)
    read(path) -> bytes
    list(prefix) -> List[str]
    exists(path) -> bool
```

**Implementations:**
- `LocalStorage` - Local filesystem
- `S3Storage` - Amazon S3
- `GCSStorage` - Google Cloud Storage

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **System Keeps Job Alive** | Checkpoints enable recovery |
| **User Owns Training Loop** | Standard save/load API |

---

## Dependencies

- **Internal:**
  - Plan 06 (model state)
  - Plan 08 (optimizer state)
  - Plan 09 (data position)

---

## Success Criteria

1. Checkpoint save completes atomically
2. Load restores exact training state
3. Works with all storage backends
4. Compatible with HuggingFace format for inference

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Save a distributed checkpoint with multiple sandbox workers and validate all expected shard files + manifest are produced.
2. Load the checkpoint into a fresh sandbox and validate state restoration is consistent across workers.
3. Fault scenario: stop a worker mid-checkpoint and validate atomicity (temporary paths cleaned up; partial checkpoints not “committed”).

