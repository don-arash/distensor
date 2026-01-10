# Plan 06: Distributed Model - The Core Wrapper

## Overview

Implement `ds.nn.DistributedModel`, the central abstraction that wraps a PyTorch model for distributed training. **Users must provide the sharding definition** - the system validates and executes it, and manages parallelism budget (worker allocation), but does not auto-generate sharding.

---

## Objectives

1. Implement DistributedModel wrapper class
2. **Require** user-provided StageMapping and TensorParallelSpec
3. Implement partition plan validation and visualization
4. System manages parallelism budget (DP/TP/PP degrees, worker allocation)
5. Handle large model initialization (meta device, remote weights)

---

## Key Design Decision: User-Defined Sharding

**The user is responsible for defining how the model is sharded.** The system:

| Responsibility | Owner |
|---------------|-------|
| Define PP stage boundaries | **User** |
| Define TP sharding dimensions | **User** |
| Ensure model is traceable | **User** |
| Validate sharding is correct | System |
| Allocate workers to stages | System |
| Execute pipeline schedule | System |
| Scale DP replicas | System |

**Rationale:**
- Technical users understand their models best
- Auto-sharding is complex and often suboptimal
- Explicit sharding is debuggable and reproducible
- System focuses on execution, not guessing

---

## Deliverables

### D6.1: Neural Network Module Structure

```
distensor/
└── nn/
    ├── __init__.py                # Public exports: DistributedModel
    ├── distributed_model.py       # Main wrapper class
    ├── sharding/
    │   ├── __init__.py
    │   ├── stage_mapping.py       # StageMapping (required)
    │   └── tensor_spec.py         # TensorParallelSpec (required for TP>1)
    ├── partition_plan.py          # PartitionPlan with visualization
    ├── analysis.py                # Model analysis (memory, compute)
    └── large_model.py             # Large model initialization helpers
```

### D6.2: Sharding Configuration Classes (Required)

**StageMapping (`sharding/stage_mapping.py`) - REQUIRED**

```
StageMapping:
    stages: Dict[int, List[str]]       # Stage ID → module names
```

**Factory Methods:**
- `StageMapping.from_ranges({0: ["embed", "layers.0:8"], ...})`
- `StageMapping.from_module_list([[...], [...], ...])`

**Validation:**
- All model modules must be assigned
- No module assigned to multiple stages
- Stage IDs must be contiguous from 0
- Number of stages must equal `parallel_config.pipeline_parallel`

**Range Syntax:**
- `"layers.0:8"` → layers.0, layers.1, ..., layers.7
- `"layers.0"` → just layers.0
- `"embed_tokens"` → exact match

**TensorParallelSpec (`sharding/tensor_spec.py`) - REQUIRED when TP > 1**

```
TensorParallelSpec:
    specs: Dict[str, Shard]            # Weight name pattern → sharding
```

**Shard Class:**
```
Shard:
    dim: int                           # Dimension to shard along
    
Replicate:
    # Marker for explicitly replicated weights
```

**Usage:**
```
TensorParallelSpec({
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),
    "layers.*.self_attn.k_proj.weight": Shard(dim=0),
    "layers.*.self_attn.v_proj.weight": Shard(dim=0),
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),
    "layers.*.mlp.gate_proj.weight": Shard(dim=0),
    "layers.*.mlp.up_proj.weight": Shard(dim=0),
    "layers.*.mlp.down_proj.weight": Shard(dim=1),
    "layers.*.input_layernorm.weight": Replicate(),
    "layers.*.post_attention_layernorm.weight": Replicate(),
})
```

**Validation:**
- All parameters in TP stages must be specified
- Shard dimensions must be valid for tensor shapes
- Patterns must match actual parameter names

### D6.3: DistributedModel Class (`distributed_model.py`)

**Initialization Signatures:**

```
# Standard: model fits in memory
DistributedModel(
    model: nn.Module,
    parallel_config: ParallelConfig,
    stage_mapping: StageMapping,                      # REQUIRED
    tensor_parallel_spec: Optional[TensorParallelSpec] = None,  # Required if TP > 1
)

# Large models: reference-based
DistributedModel.from_pretrained(
    model_id: str,                     # HuggingFace model ID
    parallel_config: ParallelConfig,
    stage_mapping: StageMapping,                      # REQUIRED
    tensor_parallel_spec: Optional[TensorParallelSpec] = None,
    token: Optional[str] = None,       # For gated models
    lora: Optional[LoRAConfig] = None,
) -> DistributedModel

# Large models: meta device + weights source
DistributedModel(
    model: nn.Module,                  # On meta device
    parallel_config: ParallelConfig,
    stage_mapping: StageMapping,                      # REQUIRED
    tensor_parallel_spec: Optional[TensorParallelSpec] = None,
    weights_source: WeightsSource = None,
)
```

**Validation on Construction:**
1. Trace model (must succeed - user's responsibility)
2. Validate stage_mapping covers all modules
3. Validate stage count matches `parallel_config.pipeline_parallel`
4. If `TP > 1`, require tensor_parallel_spec
5. Validate tensor_parallel_spec covers all TP parameters

**Key Attributes:**
- `partition_plan: PartitionPlan` - Validated partition
- `parallel_config: ParallelConfig` - Active config
- `stage_mapping: StageMapping` - User's stage definition
- `tensor_parallel_spec: Optional[TensorParallelSpec]` - User's TP definition

**Key Methods:**
- `forward_backward(batch) -> LossResult` - Main training method
- `analyze() -> Analysis` - Get memory/compute analysis
- `parameters() -> Iterator[Parameter]` - For optimizer
- `state_dict() -> Dict` - For checkpointing
- `load_state_dict(state_dict)` - For loading

### D6.4: What the System Manages (Parallelism Budget)

**System Responsibilities:**

1. **Worker Allocation:**
   - Allocate `DP × TP × PP` workers
   - Assign workers to stages based on user's mapping
   - Handle worker failures and replacement

2. **DP Scaling:**
   - Replicate the entire pipeline `DP` times
   - Coordinate gradient all-reduce across DP replicas

3. **Pipeline Scheduling:**
   - Execute 1F1B schedule within user's stage boundaries
   - Manage micro-batch flow

4. **TP Communication:**
   - Insert all-reduce/all-gather at correct points
   - Based on user's tensor_parallel_spec

**User's Sharding + System's Execution:**
```
User Provides:                    System Manages:
┌─────────────────────────┐      ┌─────────────────────────┐
│ Stage 0: embed, L0-L7   │ ──►  │ Allocate 2 TP workers   │
│ Stage 1: L8-L15         │ ──►  │ Allocate 2 TP workers   │
│ Stage 2: L16-L23        │ ──►  │ Allocate 2 TP workers   │
│ Stage 3: L24-L31, head  │ ──►  │ Allocate 2 TP workers   │
│                         │      │                         │
│ TP Spec: q_proj dim=0   │ ──►  │ Insert all-reduce after │
│          o_proj dim=1   │      │ attention computation   │
└─────────────────────────┘      └─────────────────────────┘
                                          │
                                          ▼
                                 ┌─────────────────────────┐
                                 │ Replicate 4x for DP=4   │
                                 │ Total: 32 workers       │
                                 └─────────────────────────┘
```

### D6.5: Forward-Backward Execution

**`forward_backward(batch)` Flow:**

1. **Validate batch** - Check shape, dtype
2. **Coordinate with server** - Signal step start
3. **Stream data** - Send to first PP stage workers
4. **Execute pipeline** - 1F1B schedule per user's stages
5. **Collect results** - Gather from last PP stage
6. **Build LossResult** - Aggregate with attribution

**Design Choice:**
- Synchronous call that returns when backward is complete
- Gradients accumulated in worker parameter tensors
- Actual sync happens at optimizer.step()

### D6.6: PartitionPlan (`partition_plan.py`)

**PartitionPlan Class:**
- Created from validated user sharding
- Immutable once created
- Contains all information for distributed execution
- Serializable for transport

**Key Methods:**
- `visualize()` - ASCII or rich visualization
- `summary() -> str` - Text summary
- `to_dict() -> Dict` - Dictionary representation

**Visualization Output:**
```
Pipeline Stage Layout (TP=2, PP=4, DP=4)
════════════════════════════════════════

User-Defined Stages:
────────────────────
Stage 0 (2 workers/replica)     Est. Memory: 8.2 GB    Params: 5.2B
├── embed_tokens                Replicated
└── layers.0-7                  
    ├── self_attn.q_proj        Shard(dim=0)
    ├── self_attn.o_proj        Shard(dim=1)
    └── mlp.*                   Shard(dim=0/1)

Stage 1 (2 workers/replica)     Est. Memory: 7.8 GB    Params: 4.9B
└── layers.8-15                 ...

Stage 2 (2 workers/replica)     Est. Memory: 7.8 GB    Params: 4.9B
└── layers.16-23                ...

Stage 3 (2 workers/replica)     Est. Memory: 8.0 GB    Params: 5.0B
├── layers.24-31                ...
└── lm_head                     Replicated

System Allocation:
──────────────────
Workers per replica: 8 (2 TP × 4 PP)
Total workers: 32 (8 × 4 DP)
```

### D6.7: Model Analysis (`analysis.py`)

**`model.analyze() -> Analysis`**

**Analysis Dataclass:**
- `memory_per_stage: Dict[int, float]` - GB per stage
- `compute_per_stage: Dict[int, int]` - FLOPs per stage
- `params_per_stage: Dict[int, int]` - Parameters per stage
- `balance_score: float` - 0-1 (1 = perfectly balanced)
- `estimated_bubble_fraction: float` - Pipeline bubble
- `warnings: List[str]` - Potential issues with user's sharding

**Warning Detection:**
- Imbalanced stages (>20% variance): "Stage 3 has 40% more compute than Stage 1"
- Memory pressure: "Stage 0 estimated at 95% of typical GPU memory"
- Missing TP specs: "Parameter 'layers.0.mlp.gate_proj.weight' has no TP spec"

**Note:** Analysis provides information, not automatic fixes. User decides whether to adjust their sharding.

### D6.8: Large Model Support (`large_model.py`)

**Meta Device Initialization:**
- Detect if model is on meta device
- Extract model structure without weights
- Defer weight loading to workers

**from_pretrained Flow:**
1. Fetch model config from source (small download)
2. Create model structure on meta device
3. **User provides stage_mapping and tensor_parallel_spec**
4. Validate sharding against model structure
5. Allocate workers
6. Workers download their shards per user's spec
7. Return ready DistributedModel

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Technical User Assumption** | User provides sharding; system validates and executes |
| **User Owns Training Loop** | forward_backward() fits in standard loop |
| **4D Parallelism First-Class** | User defines PP/TP; system manages DP scaling |
| **Explicit Control** | No magic auto-sharding; user sees exactly what happens |

---

## Dependencies

- **External:** torch, torch.fx
- **Internal:**
  - Plan 01 (core/config for ParallelConfig)
  - Plan 03 (comm for server coordination)
  - Plan 05 (graph for tracing and validation)
  - Plan 11 (weights for WeightsSource) - soft dependency

---

## Error Handling

**Configuration Errors (User's Sharding):**
- `ConfigurationError`: "Stage mapping missing modules: ['layers.31', 'lm_head']"
- `ConfigurationError`: "TP > 1 but no tensor_parallel_spec provided"
- `ConfigurationError`: "tensor_parallel_spec pattern 'layers.*.attn' matches no parameters"

**Traceability Errors:**
- `TraceabilityError`: "Model is not traceable. Failed at: ..."
- Include suggestion: "See docs on making models traceable"

**Validation Errors:**
- `ValidationError`: "Shard dim=2 invalid for tensor shape [8192, 8192]"
- `ValidationError`: "Stage count (3) doesn't match pipeline_parallel (4)"

---

## Testing Strategy

1. **Unit Tests:**
   - StageMapping parsing and validation
   - TensorParallelSpec pattern matching
   - Range syntax ("layers.0:8")

2. **Integration Tests:**
   - DistributedModel with valid sharding
   - Rejection of invalid sharding
   - forward_backward execution (local mode)

3. **Model Tests:**
   - Provide reference sharding configs for GPT-2, Llama
   - Validate analysis output

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Bring up a sandbox with enough workers for a small topology (e.g., 4 workers) and validate worker allocation for a simple DP×PP layout.
2. Run a minimal `forward_backward()` flow over real gRPC (even if workers are stubbed initially).
3. Fault scenario: stop one worker during orchestration and assert the system either surfaces a clear error (pre-Plan 17) or triggers the recovery path (once Plan 17 lands).

---

## Open Source Considerations

- **Reference Sharding Configs:** Provide example StageMapping/TensorParallelSpec for popular models
- **Sharding Guide:** Document how to create sharding for new architectures
- **Visualization:** Help users understand their sharding
- **Validation Messages:** Clear errors guide users to fixes

---

## Success Criteria

1. Valid user sharding is accepted and executed correctly
2. Invalid sharding produces clear, actionable errors
3. Analysis helps users understand their sharding's characteristics
4. Large model initialization works with user-provided sharding
5. forward_backward executes correctly with user's stage boundaries
