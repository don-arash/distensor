# Checkpoint Module

The `distensor.checkpoint` module provides distributed checkpoint save and load functionality for 4D-parallel training. Checkpoints include model state, optimizer state, and training position (step, epoch, data loader state).

## Two Save Paths — And When Each Fires

`distensor.checkpoint` exposes a single high-level API (`save_checkpoint` /
`load_checkpoint`), but the **save** path internally selects one of two
implementations based on whether the caller has live workers to gather
state from:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                       CHECKPOINT SAVE ROUTING                             │
└──────────────────────────────────────────────────────────────────────────┘

  User code            ──►  trainer.save_checkpoint(path)
                                        │
                                        ▼
                 ┌──────────────────────────────────────┐
                 │  Trainer._client_managers populated  │
                 │          AND _topology set?          │
                 └──────────────┬───────────────────────┘
                                │
                     ┌──────────┴──────────┐
                     │                     │
                    YES                    NO
                     │                     │
                     ▼                     ▼
    DistributedCheckpointer          CheckpointManager
        .save_distributed                 .save()
                     │                     │
                     ▼                     ▼
    Per-worker SaveCheckpointShard   save_local snapshots
    gRPC calls; each worker          model.state_dict() on
    writes its post-step shard       the driver and writes
    to a shared volume; manifest     it once (only valid for
    tagged with topology coords      single-process mode)
```

**The critical distinction:** `save_local` calls `model.state_dict()` on
the driver — which, in a real distributed run, holds only the *initial*
weights used to compile and ship stages to workers. The driver never
receives per-step updates. So `save_local` on a distributed job saves
stale initial weights, not training progress. `save_distributed` exists
precisely to fix that: it asks every worker to dump its own live
post-step shard via the `SaveCheckpointShard` gRPC.

The selector lives in `distensor/training/trainer.py` on
`Trainer.save_checkpoint` — it checks `self._client_managers` and
`self._topology`, and only the `Trainer` can reach the distributed path
because it owns the worker connections. The module-level `save_checkpoint()` convenience function
and `CheckpointManager.save()` are still fine for **single-process**
training, or for tests and cloud-side offline conversions where there
are no live workers.

## Core Components

### 1. Public API

The primary interface for checkpoint operations:

```python
from distensor.checkpoint import save_checkpoint, load_checkpoint

# Single-process path (no hub, no workers). Routes to save_local.
manifest = save_checkpoint(
    model=dist_model,
    optimizer=dist_optimizer,
    path="checkpoints/step_1000",      # Local, s3://, or gs://
    data_loader=loader,                 # Optional: save data position
    extra={"best_loss": 0.5},          # Optional: user metadata
)

# Load checkpoint (model + optimizer populated in place)
extra = load_checkpoint(
    model=dist_model,
    optimizer=dist_optimizer,
    path="checkpoints/step_1000",
    data_loader=loader,                 # Optional: restore data position
)
print(extra["best_loss"])  # 0.5
```

**For distributed runs, always prefer** `trainer.save_checkpoint(path)` —
it picks the correct path for you:

```python
from distensor.training import Trainer

trainer = Trainer(model=dist_model, optimizer=dist_optimizer, hub_endpoint="localhost:50051")
# ... run training ...
manifest = trainer.save_checkpoint("checkpoints/step_1000")
```

### 2. CheckpointManager

High-level wrapper around `save_local` / `load_local` that resolves the
storage backend from the path prefix. Does **not** coordinate with
workers and does not route to `save_distributed`.

```python
from distensor.checkpoint import CheckpointManager

manager = CheckpointManager()  # no worker args; storage is derived from the path

manifest = manager.save(
    model=dist_model,
    optimizer=dist_optimizer,
    path="checkpoints/step_1000",     # file://, s3://, or gs://
)

# List and delete
manifests = manager.list_checkpoints("checkpoints/")
manager.delete_checkpoint("checkpoints/step_500")
```

Use this directly when you know you're in single-process mode; use
`Trainer.save_checkpoint` otherwise.

### 3. DistributedCheckpointer

The low-level coordinator that implements both `save_local` (single-process
snapshot) and `save_distributed` (per-worker gather). Most users should
not construct this directly — it's driven by `CheckpointManager.save()`
and `Trainer._save_distributed_checkpoint()`.

```python
from distensor.checkpoint.distributed import DistributedCheckpointer
from distensor.checkpoint.storage import CompressionType, LocalStorage

storage = LocalStorage("/checkpoints")
checkpointer = DistributedCheckpointer(
    storage=storage,
    compression=CompressionType.NONE,
)

# Single-process path
result = checkpointer.save_local(
    model=dist_model,
    optimizer=dist_optimizer,
    checkpoint_dir="step_1000",
    step=1000,
)

# Distributed path — requires live worker clients and a topology
# assignment. Typically Trainer builds these for you and calls this
# under the hood via Trainer.save_checkpoint.
result = checkpointer.save_distributed(
    worker_clients={wid: cm.worker for wid, cm in trainer._client_managers.items()},
    checkpoint_dir="/checkpoints/step_1000",
    step=1000,
    job_id=trainer._job_id,
    save_optimizer=True,
    topology=trainer._topology,
)
```

### 4. StorageBackend

Abstract interface for checkpoint storage with local/cloud implementations:

```python
from distensor.checkpoint import StorageBackend, LocalStorage, S3Storage, GCSStorage

# Local filesystem
storage = LocalStorage(base_path="/checkpoints")
storage.write("step_100/model.pt", data)
data = storage.read("step_100/model.pt")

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

**StorageBackend interface:**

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
from distensor.checkpoint import CheckpointManifest

manifest = CheckpointManifest.from_json(
    storage.read("step_100/manifest.json").decode("utf-8")
)

print(f"Step: {manifest.step}")
print(f"Created: {manifest.created_at}")
print(f"Total size: {manifest.total_size_bytes() / 1e9:.2f} GB")
print(f"Parallel degrees: DP={manifest.model_info.data_parallel} "
      f"TP={manifest.model_info.tensor_parallel} "
      f"PP={manifest.model_info.pipeline_parallel}")

for shard in manifest.shard_files:
    print(f"  {shard.filename}: {shard.size_bytes} bytes "
          f"(stage={shard.stage_id}, dp={shard.dp_rank}, tp={shard.tp_rank})")
```

**Manifest structure:**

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

Every `ShardFileInfo` written by `save_distributed` carries
`(stage_id, dp_rank, tp_rank)` resolved from two sources in priority
order: (1) the caller-supplied `TopologyAssignment` when available —
this is the authoritative source on the trainer path, and (2) the
writing worker's self-reported `ShardLocation` fields otherwise. The
`ShardLocation` proto now carries `tp_rank` natively so out-of-band
tools that lack a topology still get correct coordinates.

### 6. Format Conversion

Convert between disTensor sharded format and HuggingFace:

```python
from distensor.checkpoint import convert_to_huggingface, convert_from_huggingface

convert_to_huggingface(
    checkpoint_path="/checkpoints/step_1000",
    output_path="/models/my_model.safetensors",
)

manifest = convert_from_huggingface(
    hf_path="/models/llama-7b.safetensors",
    output_path="/checkpoints/imported",
    tp_degree=2,
    pp_degree=2,
)
```

---

## Checkpoint Directory Layout

A checkpoint produced by `save_distributed` uses **coordinate-encoded
subdirectories**, one per `(dp_rank, tp_rank, pp_stage)` tuple. Every
worker writes exactly one model shard (and one optimizer shard when
`save_optimizer=True`) under its own coordinate directory:

```
checkpoint_step_1000/
├── manifest.json                         # Tagged with DP/TP/PP degrees
├── dp0_tp0_pp0/
│   ├── model_worker_0.pt                 # DP=0 TP=0 PP=0
│   └── optimizer_worker_0.pt
├── dp0_tp1_pp0/
│   ├── model_worker_1.pt                 # DP=0 TP=1 PP=0
│   └── optimizer_worker_1.pt
├── dp0_tp0_pp1/
│   ├── model_worker_2.pt                 # DP=0 TP=0 PP=1
│   └── optimizer_worker_2.pt
├── dp0_tp1_pp1/
│   ├── model_worker_3.pt                 # DP=0 TP=1 PP=1
│   └── optimizer_worker_3.pt
├── dp1_tp0_pp0/ …
├── dp1_tp1_pp0/ …
├── dp1_tp0_pp1/ …
└── dp1_tp1_pp1/ …
```

Each shard's state_dict uses sanitized FX-flat keys (e.g.
`layers__0.weight` rather than `layers.0.weight`), because the worker
holds a deserialized FX GraphModule whose children are registered at
the flat root. Consumers that want to merge shards back into a single
source-named state dict should drive the reconstruction logic in
`sandbox/state_gather.py::reconstruct_state_dict`.

The single-process `save_local` path uses a flatter layout
(`model/pp{stage}_tp{rank}.pt` under `checkpoint_dir`) and stores the
driver's full `model.state_dict()` once in `pp0_tp0`. It is only used
when no workers are attached.

---

## Atomicity and Fault Tolerance

`save_distributed` issues one `SaveCheckpointShard` gRPC per worker
sequentially and writes the manifest to stable storage only if every
worker succeeded. If any worker's save fails, the manifest is **not**
written, and the on-disk shard files from the failed run remain as
orphans for post-mortem inspection — the driver raises
`CheckpointError` so callers can decide whether to retry or abandon.

The `PrepareCheckpoint` / `FinalizeCheckpoint` gRPCs defined in
`distensor/proto/services.proto` still exist as reserved extension
points for a future 2-phase-commit variant, but the current save path
does not invoke them. There is no multi-phase protocol on the critical
path today.

Retry logic sits one level down, inside `WorkerClient.save_checkpoint_shard`
(see `distensor/comm/grpc_client.py`), which does bounded exponential
backoff on transient gRPC failures before giving up and propagating the
error to `save_distributed`.

---

## Compression

```python
from distensor.checkpoint import CompressionType
from distensor.checkpoint.distributed import DistributedCheckpointer
from distensor.checkpoint.storage import LocalStorage

checkpointer = DistributedCheckpointer(
    storage=LocalStorage("/checkpoints"),
    compression=CompressionType.LZ4,  # or GZIP, ZSTD, NONE
)
```

| Type | Ratio | Speed | Use Case |
|------|-------|-------|----------|
| `NONE` | 1.0x | Fastest | Large models, fast storage |
| `LZ4` | ~1.5x | Very fast | Default, good balance |
| `GZIP` | ~2.0x | Moderate | Bandwidth-constrained |
| `ZSTD` | ~2.5x | Moderate | Best compression |

---

## Integration With Training

The clean pattern for distributed training is to register a callback
that fires `trainer.save_checkpoint(path)` from the `on_train_end` or
`on_epoch_end` hook — those hooks fire **before** `Trainer.run()`'s
teardown block clears `_client_managers`, so the save still reaches the
distributed path. Saving after `run()` returns will silently fall
through to `save_local` and persist stale initial weights.

```python
from distensor.training import Trainer
from distensor.training.hooks import TrainingCallback


class EpochCheckpoint(TrainingCallback):
    """Save a distributed checkpoint at the end of every epoch."""

    def __init__(self, path_template: str) -> None:
        self._template = path_template

    def on_epoch_end(self, trainer, state) -> None:
        trainer.save_checkpoint(self._template.format(epoch=state.epoch))


trainer = Trainer(
    model=dist_model,
    optimizer=dist_optimizer,
    hub_endpoint="localhost:50051",
    callbacks=[EpochCheckpoint("checkpoints/epoch_{epoch:04d}")],
)
trainer.run(data_loader, epochs=10)
```

If you need a manual one-shot save inside a signal handler (e.g. for
preemption handling), call `trainer.save_checkpoint(path)` directly —
that is also invoked mid-training while workers are still live, so the
distributed path still applies.

---

## Testing

```bash
# Unit tests
uv run python -m unittest discover -t . -s tests/checkpoint -p 'test_*.py' -v

# End-to-end numerical validation against a torch reference
make sandbox-up
make sandbox-scenario SCENARIO=grad_correctness
make sandbox-down
```

The `grad_correctness` scenario
([docs](../../docs/architecture/data-plane/numerical-correctness.rst)) runs one
seeded distributed training step, drives `trainer.save_checkpoint` to
trigger `save_distributed`, walks the resulting manifest via
`sandbox.state_gather.reconstruct_state_dict`, and asserts the recovered
weights match a single-process torch reference bitwise (to floating-point
noise). It is the load-bearing check that the whole checkpoint save path
is persisting real post-step state.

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

    def write_atomic(self, path: str, data: bytes) -> None:
        # Redis writes are already atomic at the key level.
        self.write(path, data)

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

---

## Error Handling

All checkpoint errors raise `CheckpointError`:

```python
from distensor.core.exceptions import CheckpointError

try:
    trainer.save_checkpoint("checkpoints/step_1000")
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
| `N shard(s) failed` | One or more workers failed `SaveCheckpointShard` |

---

## File Reference

| Component | File | Key Classes/Functions |
|-----------|------|----------------------|
| Public API | `__init__.py` | `save_checkpoint()`, `load_checkpoint()` |
| Manager | `manager.py` | `CheckpointManager`, `CheckpointOptions` |
| Distributed | `distributed.py` | `DistributedCheckpointer`, `save_local`, `save_distributed` |
| Storage | `storage.py` | `StorageBackend`, `LocalStorage`, `S3Storage`, `GCSStorage` |
| Manifest | `manifest.py` | `CheckpointManifest`, `ShardFileInfo`, `TrainingState` |
| Conversion | `conversion.py` | `convert_to_huggingface()`, `merge_shards()` |
| Trainer entry point | `../training/trainer.py` | `Trainer.save_checkpoint`, `_save_distributed_checkpoint` |
| Reconstruction helper | `../../sandbox/state_gather.py` | `reconstruct_state_dict()` |
