# Plan 05: Graph Analysis - PyTorch FX Model Analysis

## Overview

Implement the graph analysis module that uses PyTorch FX to trace and analyze model architecture, estimate compute/memory requirements, and validate user-provided sharding configurations. **Models must be fully traceable** - this is a user requirement, not something the system works around.

---

## Objectives

1. Implement PyTorch FX-based graph extraction (strict mode)
2. Build operation classification and analysis
3. Create compute and memory estimation per node
4. **Validate** user-provided sharding against traced graph
5. Serialize partition plans for transport

---

## Key Design Decision: Traceable Models Required

**The system requires fully traceable models.** This is a deliberate simplification:

| Aspect | Decision |
|--------|----------|
| **Traceability** | User's responsibility to provide traceable model |
| **Failure Mode** | Fail fast with clear error if tracing fails |
| **No Fallbacks** | No "opaque nodes", no graceful degradation |
| **Rationale** | Simplifies system; aligns with technical user assumption |

**User Responsibilities:**
- Ensure model is compatible with `torch.fx.symbolic_trace()`
- Remove or refactor dynamic control flow
- Use `concrete_args` for conditional branches if needed
- Test traceability before submitting to disTensor

---

## Deliverables

### D5.1: Graph Module Structure

```
distensor/
└── graph/
    ├── __init__.py           # Public exports
    ├── tracer.py             # FX tracing (strict, no fallbacks)
    ├── analyzer.py           # Graph analysis
    ├── node.py               # Node operation definitions
    ├── estimator.py          # Compute/memory estimation
    ├── validator.py          # Validate user sharding against graph
    └── serialization.py      # Graph serialization for transport
```

### D5.2: Graph Tracer (`tracer.py`)

**Purpose:** Extract computation graph from PyTorch model

**Single Tracing Path:**
```
trace_model(model, concrete_args=None) -> fx.GraphModule
```

**Behavior:**
- Use `torch.fx.symbolic_trace()` directly
- If tracing fails, raise `TraceabilityError` with clear diagnostics
- No fallbacks, no "opaque" nodes
- Support `concrete_args` for user-specified branch resolution

**Error Reporting:**
- Identify which operation caused tracing to fail
- Suggest fix (e.g., "dynamic shape at layer X, consider using concrete_args")
- Link to documentation on making models traceable

**Design Choice:**
- Tracing failure is a **hard error**, not a warning
- User must fix their model before proceeding
- This ensures the system always has a complete graph

### D5.3: Node Classification (`node.py`)

**Operation Categories:**

```
NodeCategory:
    EMBEDDING      # Embedding lookups
    ATTENTION      # Self/cross attention
    LINEAR         # Linear/projection layers
    NORM           # LayerNorm, RMSNorm, etc.
    ACTIVATION     # ReLU, GELU, SiLU, etc.
    MEMORY         # Reshape, transpose, contiguous
    OTHER          # Other operations
```

**Node Analysis:**
- `classify_node(node) -> NodeCategory`
- Pattern matching on node.target and args
- Handle both functional and module calls

**NodeInfo Dataclass:**
- `node: fx.Node`
- `category: NodeCategory`
- `module_name: Optional[str]` - For module calls
- `estimated_flops: int`
- `estimated_memory_bytes: int`

### D5.4: Compute/Memory Estimation (`estimator.py`)

**Compute Estimation:**

Per-operation FLOP formulas:
- `Linear(in, out)`: 2 × batch × seq × in × out
- `Attention`: ~4 × batch × seq² × hidden
- `Embedding`: batch × seq × hidden (memory bound)
- `Norm`: 2 × batch × seq × hidden

**Memory Estimation:**

- **Parameter Memory:** Direct from tensor sizes
- **Activation Memory:** Output tensor sizes
- **Gradient Memory:** Same as parameters (when training)
- **Optimizer Memory:** 2× params (Adam states)

**Peak Memory Calculation:**
- Track live tensors through forward pass
- Consider gradient checkpointing impact
- Account for temporary buffers

**Estimation Accuracy:**
- Use dtype for accurate sizing (fp32 vs fp16 vs bf16)
- Account for padding and alignment
- Include framework overhead estimates

### D5.5: Graph Analyzer (`analyzer.py`)

**Public API:**

```
analyzer = GraphAnalyzer(model)
analyzed = analyzer.analyze() -> AnalyzedGraph
```

**AnalyzedGraph Dataclass:**
- `fx_graph: fx.Graph` - The traced graph
- `nodes: List[NodeInfo]` - Analyzed node info
- `total_params: int`
- `total_flops: int`
- `peak_memory_bytes: int`
- `module_list: List[str]` - All module names in execution order
- `parameter_shapes: Dict[str, Tuple]` - Shape of each parameter

**Analysis Methods:**
- `get_critical_path()` - Longest dependency chain
- `get_compute_distribution()` - Compute per module
- `get_memory_distribution()` - Memory per module
- `get_module_dependencies()` - Which modules depend on which

### D5.6: Sharding Validator (`validator.py`)

**Purpose:** Validate user-provided sharding configuration against the traced graph

**Validation Functions:**

```
validate_stage_mapping(graph: AnalyzedGraph, mapping: StageMapping) -> List[ValidationError]
validate_tensor_spec(graph: AnalyzedGraph, spec: TensorParallelSpec) -> List[ValidationError]
```

**Stage Mapping Validation:**
- All modules in graph must be assigned to a stage
- No module assigned to multiple stages
- Stage IDs contiguous from 0
- Tied weights (e.g., embed/lm_head) must be handled correctly

**Tensor Spec Validation:**
- All specified patterns must match at least one parameter
- Shard dimensions must be valid for parameter shapes
- TP-sharded layers must have matching communication patterns

**Error Reporting:**
- Clear messages: "Module 'layers.5' not assigned to any stage"
- Suggestions: "Did you mean 'layers.0:6' instead of 'layers.0:5'?"

### D5.7: Graph Serialization (`serialization.py`)

**Purpose:** Serialize partition plan for transport to workers

**Serialization Format:**
- Convert validated sharding to protobuf message
- Include all information workers need
- Compact representation for network efficiency

**Methods:**
- `to_proto(plan: PartitionPlan) -> PartitionPlanProto`
- `from_proto(proto: PartitionPlanProto) -> PartitionPlan`

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Technical User Assumption** | User provides traceable model and sharding config |
| **4D Parallelism First-Class** | Analysis supports PP stage and TP validation |
| **Fail Fast** | Tracing failure is hard error, not silent degradation |

---

## Dependencies

- **External:** torch.fx
- **Internal:**
  - Plan 01 (core/config for ParallelConfig)
  - Plan 02 (proto for serialization)

---

## Handling Special Cases

**Tied Weights:**
- Detect tied parameters (e.g., embed_tokens ↔ lm_head)
- Validate user's stage mapping handles them correctly
- Error if tied weights split across stages without explicit handling

**Residual Connections:**
- Track skip connections across stages
- Validate activations are correctly forwarded in user's mapping

---

## Testing Strategy

1. **Unit Tests:**
   - Tracing on known-traceable models
   - Node classification accuracy
   - Compute/memory estimation formulas
   - Serialization round-trip

2. **Validation Tests:**
   - Valid stage mappings pass
   - Invalid mappings produce clear errors
   - Edge cases (empty stages, single stage, etc.)

3. **Error Message Tests:**
   - Tracing failures produce actionable messages
   - Validation errors identify specific problems

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Graph analysis is primarily local, but should still have at least one sandbox-backed integration check:

1. Validate that a serialized `PartitionPlan` (or equivalent proto) can be sent over real gRPC to a sandbox worker and round-tripped/acknowledged.
2. Add a “multi-worker” scenario that ensures large-ish plans (many layers) remain within message size/timeout constraints in a realistic networked environment (compose by default; swarm optional).

---

## Open Source Considerations

- Document which model patterns are traceable
- Provide examples of making models traceable
- Clear error messages guide users to solutions
- Estimation formulas documented for transparency

---

## Success Criteria

1. Tracing succeeds on fully traceable models
2. Tracing fails fast with clear error on non-traceable models
3. Memory estimates within 10% of actual
4. Validation catches all invalid sharding configurations
5. Error messages are actionable
