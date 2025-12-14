# Plan 08: Distributed Optimizer - Gradient Sync & State Management

## Overview

Implement `ds.optim.DistributedOptimizer`, the wrapper that coordinates gradient synchronization across DP replicas and manages optimizer state in a distributed setting. This module bridges the gap between local optimizer semantics and distributed execution.

---

## Objectives

1. Wrap any PyTorch optimizer for distributed training
2. Implement gradient synchronization on `step()`
3. Support gradient clipping before sync
4. Handle optimizer state distribution (ZeRO-style partitioning)
5. Enable checkpoint save/load of optimizer state

---

## Deliverables

### D8.1: Optimizer Module Structure

```
distensor/
└── optim/
    ├── __init__.py           # Public exports: DistributedOptimizer
    ├── distributed.py        # Main optimizer wrapper
    ├── grad_sync.py          # Gradient synchronization logic
    ├── state_dict.py         # Optimizer state management
    ├── clipping.py           # Gradient clipping utilities
    └── schedulers.py         # LR scheduler wrappers
```

### D8.2: DistributedOptimizer (`distributed.py`)

**Initialization:**

```
optimizer = ds.optim.DistributedOptimizer(
    base_optimizer: torch.optim.Optimizer,
    model: DistributedModel,
    grad_clip: Optional[float] = None,
    grad_clip_type: str = "norm",      # "norm" or "value"
    sync_frequency: int = 1,           # Steps between syncs (for gradient accumulation)
)
```

**Key Attributes:**
- `base_optimizer` - The wrapped PyTorch optimizer
- `model` - Reference to DistributedModel
- `grad_clip` - Clipping threshold
- `_step_count` - Steps since last sync

**Key Methods:**
- `step()` - Sync gradients and update parameters
- `zero_grad()` - Clear gradients
- `state_dict() -> Dict` - Get optimizer state
- `load_state_dict(state_dict)` - Load optimizer state
- `param_groups` - Proxy to base optimizer

### D8.3: Gradient Synchronization (`grad_sync.py`)

**Sync Strategy:**

1. **Timing:** Sync happens in `optimizer.step()`, not during backward
2. **Scope:** Only sync across DP replicas (TP already synced via AllReduce in forward/backward)
3. **Order:** Clip → Sync → Update

**Sync Implementation:**

```
GradientSynchronizer:
    sync_gradients(model, dp_group) -> float  # Returns global grad norm
```

**Steps:**
1. Collect all parameter gradients
2. Flatten into buffer (optional, for efficiency)
3. AllReduce across DP replicas
4. Unflatten back to parameters
5. Return aggregated gradient norm

**Design Choice:**
- Sync in `step()` allows gradient accumulation
- Gradient norm computed post-sync for accuracy
- Support both flat and per-parameter sync

**Gradient Accumulation:**
- When `sync_frequency > 1`, accumulate without sync
- Sync on every Nth step
- Gradients averaged over accumulation steps

### D8.4: Gradient Clipping (`clipping.py`)

**Clipping Methods:**

1. **Norm Clipping** (`grad_clip_type="norm"`)
   - Clip global gradient norm
   - `torch.nn.utils.clip_grad_norm_` semantics
   - Computed across all DP replicas

2. **Value Clipping** (`grad_clip_type="value"`)
   - Clip individual gradient values
   - `torch.nn.utils.clip_grad_value_` semantics

**Global Norm Computation:**
- Compute local squared norm
- AllReduce to get global squared norm
- Clip if exceeds threshold

**Design Choice:**
- Clip before sync for efficiency (reduce communication of large values)
- Global norm requires communication but ensures consistency

### D8.5: Optimizer State Management (`state_dict.py`)

**State Dictionary Structure:**

```
{
    "base_optimizer_state": {...},     # From base optimizer
    "param_id_mapping": {...},         # Distributed → local param IDs
    "step_count": int,
    "grad_clip": float,
    "version": str,
}
```

**Distributed State Handling:**

For standard state:
- Each worker saves its local optimizer state
- Coordinator saves metadata

For ZeRO-style partitioning (future):
- Optimizer state sharded across workers
- Reconstruct from shards on load

**Save/Load Interface:**
```
# Via checkpoint module
ds.save_checkpoint(model, optimizer, path="...")
ds.load_checkpoint(model, optimizer, path="...")

# Direct state dict
state = optimizer.state_dict()
optimizer.load_state_dict(state)
```

### D8.6: LR Scheduler Wrappers (`schedulers.py`)

**Purpose:** Ensure LR schedulers work correctly with distributed training

**DistributedLRScheduler Wrapper:**

```
scheduler = ds.optim.DistributedLRScheduler(
    base_scheduler: torch.optim.lr_scheduler._LRScheduler,
    optimizer: DistributedOptimizer,
)
```

**Key Considerations:**
- Step counting consistent across workers
- LR changes broadcast from rank 0
- State included in checkpoints

**Common Schedulers:**
- Wrap standard PyTorch schedulers
- Provide convenience constructors:
  - `ds.optim.CosineAnnealingLR(...)`
  - `ds.optim.LinearWarmup(...)`
  - `ds.optim.OneCycleLR(...)`

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **User Owns Training Loop** | Standard `optimizer.step()` semantics |
| **Global Batch = Optimization Unit** | Sync semantics align with global batch |
| **Technical User Assumption** | Gradient clipping, sync frequency configurable |

---

## Dependencies

- **External:** torch
- **Internal:**
  - Plan 06 (nn/distributed_model for model reference)
  - Plan 07 (primitives for AllReduce)
  - Plan 03 (comm for coordination)

---

## Gradient Flow

```
forward_backward()          optimizer.step()
      │                           │
      ▼                           ▼
  ┌──────────────┐         ┌──────────────┐
  │ Compute      │         │ Clip         │
  │ gradients    │         │ gradients    │
  │ (per worker) │         │ (local)      │
  └──────┬───────┘         └──────┬───────┘
         │                        │
    Accumulated in                │
    param.grad                    ▼
                           ┌──────────────┐
                           │ AllReduce    │
                           │ across DP    │
                           └──────┬───────┘
                                  │
                                  ▼
                           ┌──────────────┐
                           │ Update       │
                           │ parameters   │
                           └──────────────┘
```

---

## Mode-Specific Behavior

**local mode:**
- No actual sync (single process)
- Gradient clipping applied locally
- Fast iteration

**local_distributed mode:**
- Real AllReduce across processes
- Test sync logic

**production mode:**
- Full distributed sync
- Optimized collectives

---

## Error Handling

- Detect NaN/Inf gradients before sync
- Raise `TrainingError` with gradient statistics
- Option to skip step on NaN (`skip_on_nan=True`)

---

## Testing Strategy

1. **Unit Tests:**
   - Gradient clipping correctness
   - State dict serialization
   - Sync frequency behavior

2. **Integration Tests:**
   - Full step with mock distributed model
   - Checkpoint round-trip
   - Scheduler integration

3. **Numerical Tests:**
   - Compare to single-GPU training (should match with DP=1)
   - Gradient accumulation equivalence

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Validate DP gradient sync correctness across multiple sandbox workers (small model, small tensors).
2. Add a network shaping scenario to force DP AllReduce to become “slow” and ensure timing/telemetry surfaces the communication overhead clearly.
3. Fault scenario: kill one DP replica right before or during `step()` and assert a clear, actionable error surface (full recovery semantics land with Plan 17).

---

## Open Source Considerations

- Compatible with any PyTorch optimizer
- Clear documentation on sync semantics
- Examples with popular optimizers (Adam, SGD, LAMB)
- Migration guide from DDP/FSDP

---

## Success Criteria

1. Wraps any PyTorch optimizer correctly
2. Gradient sync produces correct averaged gradients
3. Gradient clipping works across DP replicas
4. State dict save/load works correctly
5. Scheduler integration maintains correct LR

