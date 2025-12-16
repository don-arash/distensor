# Distributed Optimizer Module

## Design Philosophy

The `distensor.optim` module provides distributed training optimization that integrates seamlessly with PyTorch optimizers while handling the complexities of 4D parallelism (DP, TP, PP, SP).

### Core Principles

1. **Wrapper Pattern**: `DistributedOptimizer` wraps any PyTorch optimizer rather than reimplementing optimization algorithms. This ensures compatibility with the full PyTorch optimizer ecosystem.

2. **Shard-Local Optimization**: Each worker optimizes only its local shard of the model. Gradient synchronization happens *before* the optimizer step, ensuring all DP replicas have consistent gradients.

3. **Separation of Concerns**:
   - `GradientSynchronizer` handles DP gradient AllReduce
   - `ClipType` and clipping functions handle gradient health
   - `DistributedOptimizerState` handles checkpoint save/load
   - `DistributedLRScheduler` wraps PyTorch schedulers

4. **Fail-Fast on Errors**: NaN/Inf gradients raise `TrainingError` immediately rather than silently corrupting training.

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
```

## How It Works with Sharded Models

In distributed training, each worker holds a **shard** of the full model:

```
Full Model: [Layer0, Layer1, Layer2, Layer3]

Worker 0 (PP=0, TP=0): [Layer0_shard0, Layer1_shard0]  ← Stage 0
Worker 1 (PP=0, TP=1): [Layer0_shard1, Layer1_shard1]  ← Stage 0
Worker 2 (PP=1, TP=0): [Layer2_shard0, Layer3_shard0]  ← Stage 1
Worker 3 (PP=1, TP=1): [Layer2_shard1, Layer3_shard1]  ← Stage 1
```

### Training Step Flow

```python
# Each worker runs this independently on its shard
optimizer = DistributedOptimizer(
    Adam(local_shard.parameters()),
    dist_model,
    sync_gradients=True,  # Enable DP sync
)

# 1. Forward pass (local shard only)
loss = local_shard(input_activations)

# 2. Backward pass (computes local gradients)
loss.backward()

# 3. Optimizer step (handles sync + update)
optimizer.step()
#   ├── Clip gradients (optional)
#   ├── AllReduce gradients across DP replicas
#   └── Apply optimizer update to local shard
```

### Gradient Synchronization

For Data Parallelism, gradients must be averaged across replicas:

```
DP Replica 0: grad_0 ──┐
                       ├── AllReduce ──► avg_grad
DP Replica 1: grad_1 ──┘

# Both replicas now have identical avg_grad
# Optimizer step produces identical weight updates
```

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
    sync_gradients=True,
    clip_grad_norm=1.0,  # Optional gradient clipping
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
from distensor.optim import DistributedLRScheduler, create_cosine_annealing_lr

# Create scheduler
scheduler = create_cosine_annealing_lr(optimizer, T_max=1000, eta_min=1e-6)

# Or wrap existing scheduler
scheduler = DistributedLRScheduler(
    torch.optim.lr_scheduler.StepLR(optimizer.base_optimizer, step_size=100)
)

# Training loop
for epoch in range(num_epochs):
    for batch, labels in dataloader:
        optimizer.zero_grad()
        result = model.forward_backward(batch, labels)
        optimizer.step()
    scheduler.step()
```

### Checkpointing

```python
# Save checkpoint
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": epoch,
}
torch.save(checkpoint, "checkpoint.pt")

# Load checkpoint
checkpoint = torch.load("checkpoint.pt")
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
```

## Extension Guide

### Custom Gradient Clipping

```python
from distensor.optim.clipping import ClipType, compute_grad_norm

class CustomDistributedOptimizer(DistributedOptimizer):
    def __init__(self, *args, clip_percentile: float = 99.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._clip_percentile = clip_percentile
        self._grad_history: list[float] = []
    
    def step(self) -> None:
        # Compute current grad norm
        norm = compute_grad_norm(self._model.parameters())
        self._grad_history.append(norm)
        
        # Adaptive clipping based on history
        if len(self._grad_history) > 100:
            import numpy as np
            threshold = np.percentile(self._grad_history[-1000:], self._clip_percentile)
            if norm > threshold:
                self._clip_grad_norm = threshold
        
        super().step()
```

### Custom Synchronization Strategy

```python
from distensor.optim.grad_sync import GradientSynchronizer, SyncStats

class SparseSynchronizer(GradientSynchronizer):
    """Only sync gradients above a threshold."""
    
    def __init__(self, *args, threshold: float = 1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        self._threshold = threshold
    
    def synchronize(self, parameters) -> SyncStats:
        # Zero out small gradients before sync
        for param in parameters:
            if param.grad is not None:
                mask = param.grad.abs() < self._threshold
                param.grad[mask] = 0.0
        
        return super().synchronize(parameters)
```

### Adding New Optimizer State Tracking

```python
from distensor.optim.state_dict import (
    DistributedOptimizerState,
    OptimizerStateMetadata,
)

def save_with_custom_metadata(optimizer: DistributedOptimizer) -> dict:
    """Save optimizer with custom training metrics."""
    state = optimizer.state_dict()
    
    # Add custom metadata
    state["custom"] = {
        "total_steps": optimizer.current_step,
        "best_loss": optimizer.best_loss,
        "grad_norm_history": optimizer.grad_norm_history[-100:],
    }
    
    return state
```

## Module Structure

```
distensor/optim/
├── __init__.py          # Public API exports
├── distributed.py       # DistributedOptimizer class
├── grad_sync.py         # GradientSynchronizer, bucketing
├── clipping.py          # Gradient clipping utilities
├── state_dict.py        # Checkpoint save/load
└── schedulers.py        # LR scheduler wrappers
```

## Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `sync_gradients` | bool | True | Enable DP gradient AllReduce |
| `clip_grad_norm` | float | None | Max gradient norm (L2) |
| `clip_grad_value` | float | None | Max gradient value |
| `bucket_size_mb` | float | 25.0 | Gradient bucket size for AllReduce |
| `check_grad_health` | bool | True | Raise on NaN/Inf gradients |

## Testing

```bash
# Run optimizer tests
make test-optim

# Or directly
uv run python -m unittest discover -t . -s tests/optim -p 'test_*.py' -v
```

