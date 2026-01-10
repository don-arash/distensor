# Plan 07b: Synchronization Model - Communication Patterns

## Overview

This document clarifies **where and how synchronization happens** in disTensor's 4D parallel training. Understanding this is essential for both implementation and performance optimization.

---

## The Three Communication Patterns

disTensor uses three distinct communication patterns, each with different characteristics:

| Pattern | Parallelism | When | Type | Participants |
|---------|-------------|------|------|--------------|
| **TP Sync** | Tensor Parallel | During forward/backward | AllReduce | TP group (2-8 workers) |
| **PP Transfer** | Pipeline Parallel | During forward/backward | P2P | Adjacent stages |
| **DP Sync** | Data Parallel | At optimizer.step() | AllReduce | All DP replicas |

---

## 1. Tensor Parallel Communication (TP)

### When It Happens

TP communication happens **inside each sharded layer** during forward and backward passes. For a typical transformer layer, there are multiple sync points:

### Communication Pattern

For column-parallel → row-parallel (Megatron-style):

```
Column-Parallel Linear (e.g., q_proj, k_proj, v_proj)
───────────────────────────────────────────────────
Input: X [batch, seq, hidden]     (replicated on all TP workers)

Worker 0: Y_0 = X @ W[:, :hidden/2]    → Y_0 [batch, seq, hidden/2]
Worker 1: Y_1 = X @ W[:, hidden/2:]    → Y_1 [batch, seq, hidden/2]

Output: Each worker has partial result, NO SYNC YET


Row-Parallel Linear (e.g., o_proj)
───────────────────────────────────────────────────
Input: Partial from previous layer

Worker 0: Z_0 = Y_0 @ W_0             → partial_out_0
Worker 1: Z_1 = Y_1 @ W_1             → partial_out_1

         ▼▼▼▼▼▼▼▼ AllReduce ▼▼▼▼▼▼▼▼
         
Output: Z = Z_0 + Z_1                 (identical on all workers)
```

### Sync Points Per Transformer Layer

For a standard transformer block:
1. **Attention output** (after o_proj): AllReduce
2. **MLP output** (after down_proj): AllReduce

Total: ~2 AllReduce per layer × num_layers

### TP Group Characteristics

- **Size:** Small (typically 2, 4, or 8 workers)
- **Latency requirement:** Very low (sync happens many times per step)
- **Workers:** Must be co-located or have fast interconnect
- **Algorithm:** Ring AllReduce (small group, latency-sensitive)

---

## 2. Pipeline Parallel Communication (PP)

### When It Happens

PP communication is **point-to-point activation/gradient transfer** between adjacent stages. NOT a collective operation.

### Communication Pattern (1F1B Schedule)

```
Micro-batch 0 flowing through pipeline:

Forward:
┌─────────┐         ┌─────────┐         ┌─────────┐         ┌─────────┐
│ Stage 0 │──act──► │ Stage 1 │──act──► │ Stage 2 │──act──► │ Stage 3 │
└─────────┘   P2P   └─────────┘   P2P   └─────────┘   P2P   └─────────┘
                                                                  │
                                                                loss
                                                                  │
Backward:                                                         ▼
┌─────────┐         ┌─────────┐         ┌─────────┐         ┌─────────┐
│ Stage 0 │◄─grad── │ Stage 1 │◄─grad── │ Stage 2 │◄─grad── │ Stage 3 │
└─────────┘   P2P   └─────────┘   P2P   └─────────┘   P2P   └─────────┘
```

### What Gets Transferred

**Forward:** Activation tensors
- Shape: `[micro_batch, seq_len, hidden_size]`
- Size: ~MB to GB depending on batch/model size

**Backward:** Gradient tensors (same shape as activations)

### PP Communication Characteristics

- **Type:** Point-to-point (NOT collective)
- **Latency tolerance:** Medium (can pipeline/overlap)
- **No sync:** Stages don't wait for each other except for direct dependencies
- **Algorithm:** Direct TCP/gRPC send/receive

---

## 3. Data Parallel Communication (DP)

### When It Happens

DP communication happens **once per training step** at `optimizer.step()`, NOT during forward/backward.

### Communication Pattern

```
During forward_backward():
────────────────────────────────────────────────────────────────
DP Replica 0: Run full pipeline, accumulate gradients locally
DP Replica 1: Run full pipeline, accumulate gradients locally
DP Replica 2: Run full pipeline, accumulate gradients locally
DP Replica 3: Run full pipeline, accumulate gradients locally

(NO COMMUNICATION - all replicas run independently)


At optimizer.step():
────────────────────────────────────────────────────────────────
All Replicas:
    for each parameter:
        gradient = AllReduce(local_gradient) / DP_degree
        parameter -= lr * gradient
```

### What Gets Synchronized

**Gradients for all parameters**, aggregated across DP replicas.

For a 7B model:
- ~7B parameters × 4 bytes (fp32 grad) = ~28GB
- Or ~14GB with fp16/bf16 gradients
- With gradient compression: much less

### DP Communication Characteristics

- **Size:** Large (all gradients for entire model)
- **Frequency:** Once per step
- **Latency tolerance:** High (can overlap with computation)
- **Algorithm:** Ring AllReduce (large data, bandwidth-bound) or Hierarchical

---

## Complete Picture: One Training Step

```
Training Step with DP=4, TP=2, PP=4
═══════════════════════════════════════════════════════════════════════════════

Each DP replica has: 4 PP stages × 2 TP workers = 8 workers
Total workers: 4 DP × 8 = 32 workers

Step 1: forward_backward(batch)
───────────────────────────────────────────────────────────────────────────────

  DP Replica 0                           DP Replica 1
  ┌─────────────────────────────────┐    ┌─────────────────────────────────┐
  │ Stage 0 (TP: W0, W1)            │    │ Stage 0 (TP: W8, W9)            │
  │   ├─ AllReduce within TP ───────│────│─── (independent)                │
  │   └─ Send activations ──────────│──┐ │                                 │
  │ Stage 1 (TP: W2, W3)            │  │ │ Stage 1 (TP: W10, W11)          │
  │   ├─ Receive activations ◄──────│──┘ │                                 │
  │   ├─ AllReduce within TP        │    │   ├─ AllReduce within TP        │
  │   └─ Send activations ──────────│──┐ │                                 │
  │ Stage 2 ...                     │  │ │ Stage 2 ...                     │
  │ Stage 3 ...                     │  │ │ Stage 3 ...                     │
  └─────────────────────────────────┘  │ └─────────────────────────────────┘
                                       │
  (Gradients flow backward similarly)  │  (DP replicas are INDEPENDENT here)
                                       │
                                       └─ P2P transfers within each replica

Step 2: optimizer.step()
───────────────────────────────────────────────────────────────────────────────

  NOW all DP replicas synchronize:
  
  ┌───────────────────────────────────────────────────────────────────────────┐
  │                                                                           │
  │    DP Replica 0    DP Replica 1    DP Replica 2    DP Replica 3          │
  │         │               │               │               │                 │
  │         └───────────────┴───────────────┴───────────────┘                 │
  │                              │                                            │
  │                     AllReduce (Ring)                                      │
  │                              │                                            │
  │                      Averaged Gradients                                   │
  │                              │                                            │
  │                     Parameter Update                                      │
  │                                                                           │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## Implementation Responsibilities

### User Provides (via TensorParallelSpec)

The user's `TensorParallelSpec` implicitly defines where TP AllReduce happens:

```python
TensorParallelSpec({
    # Column-parallel: shard output dimension
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),
    
    # Row-parallel: shard input dimension
    # System knows to insert AllReduce AFTER this layer
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),
})
```

### System Handles

1. **TP AllReduce insertion:** Based on TensorParallelSpec, system knows where to sync
2. **PP activation transfer:** Based on StageMapping, system transfers between stages
3. **DP gradient sync:** At optimizer.step(), system AllReduces across replicas

---

## Communication Algorithm Selection

| Communication | Default Algorithm | When to Change |
|--------------|-------------------|----------------|
| TP AllReduce | Ring | Small groups, always fast |
| PP Transfer | Direct P2P | Always P2P |
| DP AllReduce | Ring | Hierarchical for cross-region |

### Configurable in ParallelConfig

```python
ParallelConfig(
    data_parallel=8,
    tensor_parallel=2,
    pipeline_parallel=4,
    allreduce_op="ring",        # For DP gradient sync
    # TP uses ring by default (small groups)
)
```

---

## Performance Implications

### TP Sync Overhead

- Many small AllReduces
- Need low-latency interconnect (NVLink, InfiniBand)
- Why TP degree is typically small (2-8)

### PP Transfer Overhead

- Moderate-size P2P transfers
- Pipeline bubble is the main overhead (not communication)
- 1F1B schedule minimizes bubble

### DP Sync Overhead

- One large AllReduce
- Can overlap with computation (async)
- Gradient compression can help

---

## Key Insight: No Global Barrier

**There is no single global synchronization point where all 32 workers wait.**

- TP syncs: Small groups sync frequently (but independently)
- PP: P2P transfers (no collective)
- DP: Sync only at optimizer.step() (once per step)

This allows high utilization despite heterogeneous workers.

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Use the sandbox mesh emulator to validate the communication patterns described here under realistic network conditions:

1. Configure network shaping to simulate “fast TP / slower PP links / slow DP links” and ensure measured topology reflects the intended hierarchy.
2. Add a failure scenario (kill a worker in a TP group vs. kill a PP stage) and verify the observed symptoms match the expectations in this document (hang points, timeouts, error surfaces).

