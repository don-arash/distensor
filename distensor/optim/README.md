# Distributed Optimizer Module

The `distensor.optim` module provides distributed training optimization that integrates seamlessly with PyTorch optimizers while handling the complexities of 4D parallelism (DP, TP, PP, SP).

## Design Philosophy

### Core Principles

1. **Wrapper Pattern**: `DistributedOptimizer` wraps any PyTorch optimizer rather than reimplementing optimization algorithms. This ensures compatibility with the full PyTorch optimizer ecosystem (Adam, AdamW, SGD, etc.).

2. **Shard-Local Optimization**: Each worker optimizes only its local shard of the model. Gradient synchronization happens *before* the optimizer step, ensuring all DP replicas have consistent gradients and thus identical weight updates.

3. **Separation of Concerns**:
   - `DistributedOptimizer` — user-facing wrapper for local/distributed training
   - `GradientSynchronizer` — DP gradient AllReduce with bucketing
   - `ClipType` and clipping functions — gradient health and clipping
   - `DistributedOptimizerState` — checkpoint save/load
   - `DistributedLRScheduler` — LR scheduler wrapper

4. **Fail-Fast on Errors**: NaN/Inf gradients raise `TrainingError` immediately rather than silently corrupting training. This is critical in production to avoid wasting compute on diverged training runs.

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| Wrap PyTorch optimizers | No need to reimplement Adam/SGD; users get full PyTorch ecosystem |
| Clip before sync | Reduces bandwidth by clipping large gradients early |
| Bucketed AllReduce | Amortizes communication latency over multiple parameters |
| Version-tagged state dicts | Enables backward-compatible checkpoint loading |
| Separate local vs distributed modes | Same API works for local testing and multi-node training |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DistributedOptimizer                         │
│  - Wraps PyTorch optimizer (Adam, SGD, etc.)                   │
│  - Coordinates gradient sync before step()                     │
│  - Applies gradient clipping                                   │
│  - Tracks gradient norms for monitoring                        │
└─────────────────────────────────────────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐    ┌─────────────────┐    ┌────────────────┐
│ GradientSync  │    │ GradientClipping│    │ StateDictMgmt  │
│ - DP AllReduce│    │ - Norm clipping │    │ - Save/Load    │
│ - Bucketing   │    │ - Value clipping│    │ - Versioning   │
└───────────────┘    └─────────────────┘    └────────────────┘
        │                      │
        ▼                      ▼
┌────────────────────────────────────────────────────────────────┐
│                 Per-Node Local Optimizers                       │
│  (ModelShard creates matching optimizer from OptimizerSpec)    │
└────────────────────────────────────────────────────────────────┘
```

## Module Structure

```
distensor/optim/
├── __init__.py          # Public API exports
├── distributed.py       # DistributedOptimizer class
├── grad_sync.py         # GradientSynchronizer, bucketing
├── clipping.py          # Gradient clipping utilities
├── state_dict.py        # Checkpoint save/load
├── schedulers.py        # LR scheduler wrappers
└── README.md            # This file
```

## How It Works

### Local Mode (Single Process)

In local mode, `DistributedOptimizer` behaves like a thin wrapper around the base optimizer, adding gradient clipping and health checks:

```python
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer

# Create model (local testing, no real distribution)
dist_model = DistributedModel(model, config, stage_mapping)

# Wrap optimizer
optimizer = DistributedOptimizer(
    torch.optim.Adam(dist_model.parameters(), lr=1e-4),
    dist_model,
    grad_clip=1.0,  # Gradient clipping
)

# Training loop - runs locally
for batch, labels in dataloader:
    optimizer.zero_grad()
    result = dist_model.forward_backward(batch, labels)
    optimizer.step()  # Clips gradients, then updates
```

### Distributed Mode (Multi-Node)

In distributed mode, the `Trainer` orchestrates optimizer execution across nodes:

```
┌─────────────────┐                           ┌─────────────────┐
│     Trainer     │                           │      Node       │
│                 │   1. LoadShardRequest     │                 │
│ DistributedOpt  │ ──────────────────────►  │  ModelShard     │
│   (AdamW,       │   (optimizer_config)      │                 │
│    lr=1e-4,     │                           │  Creates local  │
│    grad_clip=1) │                           │  AdamW matching │
│                 │                           │  user config    │
│                 │   2. Forward/Backward     │                 │
│                 │ ──────────────────────►  │  Computes grads │
│                 │                           │                 │
│                 │   3. SyncGradients        │                 │
│                 │ ──────────────────────►  │  DP AllReduce   │
│                 │   (DP AllReduce)          │                 │
│                 │                           │                 │
│                 │   4. OptimizerStepCommand │                 │
│                 │ ──────────────────────►  │  Clips grads    │
│                 │   (grad_clip=1.0)         │  Calls .step()  │
└─────────────────┘                           └─────────────────┘
```

The key insight: **each node has its own local optimizer** (created from `OptimizerSpec`), and all nodes execute the same optimizer step in parallel. Since gradients are synchronized via AllReduce, all replicas apply identical updates.

### Gradient Synchronization

For Data Parallelism, gradients must be averaged across replicas before the optimizer step:

```
DP Replica 0: grad_0 ──┐
                       ├── AllReduce(AVG) ──► avg_grad
DP Replica 1: grad_1 ──┘

# Both replicas now have identical avg_grad
# Optimizer step produces identical weight updates
```

### Parallelism Handling

| Parallelism | Gradient Handling | Optimizer Step |
|-------------|-------------------|----------------|
| **DP** | AllReduce(AVG) across replicas before step | Each replica updates its full model copy |
| **TP** | No extra sync (handled during forward/backward via TPSyncExecutor) | Each shard updates its parameters |
| **PP** | No cross-stage sync (stages are independent) | Each stage updates its layers |

## Downstream Integration

### 1. Trainer (`distensor/training/trainer.py`)

The `Trainer` uses `DistributedOptimizer` for coordinating training:

```python
from distensor.training import Trainer
from distensor.optim import DistributedOptimizer

optimizer = DistributedOptimizer(
    torch.optim.AdamW(dist_model.parameters(), lr=1e-4),
    dist_model,
    grad_clip=1.0,
)

trainer = Trainer(
    model=dist_model,
    optimizer=optimizer,
    hub_endpoint="localhost:50051",
)

# Trainer.fit() internally:
# 1. Extracts optimizer config via extract_optimizer_config()
# 2. Sends to nodes via LoadShardRequest.optimizer_config
# 3. Calls _distributed_optimizer_step() after backward passes
result = trainer.fit(data_loader, epochs=10)
```

### 2. ModelShard (`distensor/node/shard.py`)

Each compute node's `ModelShard` creates a local optimizer from `OptimizerSpec`:

```python
# On the node side (simplified):
spec = OptimizerSpec(
    optimizer_type="adamw",
    learning_rate=1e-4,
    weight_decay=0.01,
)

shard = ModelShard(optimizer_spec=spec)
shard.load_from_bytes(model_weights)  # Creates optimizer

# After SyncGradients command:
result = shard.optimizer_step(grad_clip_norm=1.0)
# result.grad_norm_before_clip, result.grad_norm_after_clip
```

### 3. Checkpoint Manager (`distensor/checkpoint/manager.py`)

Checkpoints save/restore optimizer state:

```python
from distensor.checkpoint import save_checkpoint, load_checkpoint

# Save includes optimizer state
manifest = save_checkpoint(model, optimizer, "checkpoints/step_1000")

# Load restores optimizer state including step_count, momentum buffers
load_checkpoint(model, optimizer, "checkpoints/step_1000")
```

### 4. Distributed Optimizer Step (`distensor/training/optimizer_step.py`)

The actual distributed step orchestration:

```python
# Called by Trainer._distributed_optimizer_step()
max_grad_norm = distributed_optimizer_step(
    client_managers,
    current_step=step,
    job_id=job_id,
    grad_clip=1.0,  # From DistributedOptimizer.grad_clip
)
# Sends SyncGradients + OptimizerStepCommand to all workers
```

## Production Considerations

### Memory Usage

| Component | Memory Impact | Notes |
|-----------|---------------|-------|
| Optimizer state | 2x param memory for Adam/AdamW | Momentum + variance buffers |
| Gradient buckets | Configurable via `bucket_size_mb` | Default 25MB, tune for your network |
| Gradient accumulation | No extra memory | Gradients accumulate in-place |

**Recommendation**: For memory-constrained nodes, consider SGD (no momentum buffers) or reduce bucket size.

### Performance Tuning

| Parameter | Default | When to Change |
|-----------|---------|----------------|
| `bucket_size_mb` | 25.0 | Increase for high-bandwidth networks, decrease for low-latency requirements |
| `sync_frequency` | 1 | Set >1 for gradient accumulation (useful for small batch sizes) |
| `allreduce_algorithm` | "ring" | Use "hierarchical" for multi-node with slow inter-node links |

### Failure Modes

| Failure | Behavior | Mitigation |
|---------|----------|------------|
| NaN/Inf gradients | `TrainingError` raised immediately | Set `skip_on_nan=True` to skip step instead |
| Node failure during sync | Sync hangs/times out | Hub handles node failure, reassigns work |
| Checkpoint load mismatch | `ValueError` if strict=True | Use `strict=False` for partial loading |

### Gradient Clipping Strategies

```python
# Norm clipping (default) - preserves gradient direction
optimizer = DistributedOptimizer(
    base_opt, model,
    grad_clip=1.0,
    grad_clip_type="norm",  # Clips ||grad||₂ to 1.0
)

# Value clipping - clips per-element
optimizer = DistributedOptimizer(
    base_opt, model,
    grad_clip=0.5,
    grad_clip_type="value",  # Clips each element to [-0.5, 0.5]
)
```

**Production note**: Norm clipping is almost always preferred as it preserves gradient direction. Value clipping can distort the update direction but prevents any single parameter from dominating.

## Usage Examples

### Basic Usage

```python
import torch
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer

# Create distributed model
model = DistributedModel(base_model, parallel_config, stage_mapping)

# Wrap optimizer
optimizer = DistributedOptimizer(
    torch.optim.Adam(model.parameters(), lr=1e-4),
    model,
    grad_clip=1.0,
)

# Training loop
for batch, labels in dataloader:
    optimizer.zero_grad()
    result = model.forward_backward(batch, labels)
    optimizer.step()
    print(f"Loss: {result.loss:.4f}, Grad norm: {optimizer.last_grad_norm:.4f}")
```

### With Learning Rate Scheduler

```python
from distensor.optim import create_warmup_cosine_lr

# Warmup + cosine annealing (common for transformers)
scheduler = create_warmup_cosine_lr(
    optimizer,
    warmup_steps=1000,
    total_steps=100000,
    min_lr=1e-6,
)

# Training loop
for step, (batch, labels) in enumerate(dataloader):
    optimizer.zero_grad()
    result = model.forward_backward(batch, labels)
    optimizer.step()
    scheduler.step()  # Call after optimizer.step()
```

### Gradient Accumulation

```python
# Accumulate gradients over 4 micro-batches before sync
optimizer = DistributedOptimizer(
    torch.optim.Adam(model.parameters(), lr=1e-4),
    model,
    sync_frequency=4,  # Sync every 4 steps
    grad_clip=1.0,
)

# Each step() accumulates; actual sync + update every 4th call
for batch, labels in dataloader:
    optimizer.zero_grad()
    result = model.forward_backward(batch, labels)
    optimizer.step()  # Syncs and updates on steps 4, 8, 12, ...
```

### Checkpointing

```python
# Save checkpoint
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),  # Includes step_count, metadata
    "epoch": epoch,
}
torch.save(checkpoint, "checkpoint.pt")

# Load checkpoint
checkpoint = torch.load("checkpoint.pt")
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
# optimizer.step_count is restored automatically
```

## Extension Guide

### Custom Gradient Clipping

```python
from distensor.optim import DistributedOptimizer
from distensor.optim.clipping import compute_grad_norm

class AdaptiveClipOptimizer(DistributedOptimizer):
    """Adaptive gradient clipping based on gradient history."""

    def __init__(self, *args, clip_percentile: float = 99.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._clip_percentile = clip_percentile
        self._grad_history: list[float] = []

    def step(self, closure=None):
        # Compute and track gradient norm
        norm = compute_grad_norm(self._model.parameters()).item()
        self._grad_history.append(norm)

        # Adaptive clipping based on history
        if len(self._grad_history) > 100:
            import numpy as np
            threshold = np.percentile(self._grad_history[-1000:], self._clip_percentile)
            self._grad_clip = threshold  # Update clip threshold

        return super().step(closure)
```

### Custom Synchronization Strategy

```python
from distensor.optim.grad_sync import GradientSynchronizer, SyncStats

class SparseSynchronizer(GradientSynchronizer):
    """Only sync gradients above a threshold (gradient sparsification)."""

    def __init__(self, *args, threshold: float = 1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        self._threshold = threshold

    def sync_gradients(self, parameters, context) -> SyncStats:
        # Zero out small gradients before sync (saves bandwidth)
        for param in parameters:
            if param.grad is not None:
                mask = param.grad.abs() < self._threshold
                param.grad[mask] = 0.0

        return super().sync_gradients(parameters, context)
```

## Configuration Reference

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `grad_clip` | float \| None | None | Maximum gradient norm (L2) or value |
| `grad_clip_type` | str | "norm" | Clipping method: "norm" or "value" |
| `sync_frequency` | int | 1 | Steps between gradient syncs (gradient accumulation) |
| `skip_on_nan` | bool | False | Skip step on NaN/Inf gradients instead of raising |
| `bucket_size_mb` | float | 25.0 | Gradient bucket size for AllReduce |
| `allreduce_algorithm` | str | "ring" | AllReduce algorithm (ring, tree, hierarchical) |
| `dp_context` | CollectiveContext | None | DP collective context (required for distributed sync) |

## Testing

```bash
# Run all optimizer tests
make test-optim

# Or directly with pytest
uv run pytest tests/optim/ -v

# Test specific components
uv run pytest tests/optim/test_distributed.py -v
uv run pytest tests/optim/test_clipping.py -v
uv run pytest tests/optim/test_grad_sync.py -v
uv run pytest tests/optim/test_schedulers.py -v
```

## See Also

- `distensor.training.Trainer` — High-level training orchestration
- `distensor.node.shard.ModelShard` — Node-local model shard with optimizer
- `distensor.checkpoint` — Distributed checkpoint save/load
- `distensor.primitives` — Collective communication primitives (AllReduce)
