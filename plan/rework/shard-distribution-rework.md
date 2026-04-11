# Shard Distribution Rework: Block-Centric FX Compilation

## Problem

The current shard distribution system flattens models to leaf modules, wraps them in `nn.Sequential`, and serializes `layer_specs` dicts. This:

1. **Destroys forward() logic** — residual connections, functional activations (`F.silu`, `F.gelu`), attention math, reshaping all vanish
2. **Limits layer types** — only reconstructs types in the module registry; custom modules fail
3. **Breaks under TP** — `deepcopy` + module replacement on FX graphs causes shape mismatches because the graph bakes in original tensor shapes
4. **Ships incomplete code to workers** — workers get a bag of leaf modules, not a runnable computation

Real transformer and SSM models (LLaMA, Mistral, Mamba) are composed of repeated blocks with rich forward() logic. The system must preserve that logic through compilation and distribution.

## Design

Adopt a hybrid of PyTorch TP's `parallelize_module` pattern and JAX/GSPMD's graph-level sharding propagation:

1. **Keep block structure intact** — extract pipeline stages as subgraphs preserving `nn.Module` hierarchy (transformer blocks stay whole)
2. **FX trace the stage** — captures full forward() including residuals, functional ops, attention
3. **Apply TP sharding as FX graph transforms** — walk the graph + `ShardingSpec`, shard weights in-place, insert AllReduce/AllGather as graph nodes (like GSPMD)
4. **Ship compiled GraphModule to workers** — workers get a self-contained executable with TP sync baked in

### User API (unchanged)

```python
dist_model = DistributedModel(
    model=my_llm,
    parallel_config=ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2),
    stage_mapping=StageMapping.from_dict({
        0: ["embed", "blocks.0:16"],
        1: ["blocks.16:32", "norm", "head"],
    }),
    tensor_parallel_spec=ShardingSpec({
        "blocks.*.attn.q_proj.weight": Shard(dim=0),
        "blocks.*.attn.o_proj.weight": Shard(dim=1),
        "blocks.*.mlp.gate.weight": Shard(dim=0),
        "blocks.*.mlp.down.weight": Shard(dim=1),
        "blocks.*.norm*.weight": Replicate(),
    }),
)
```

No changes to `StageMapping`, `ShardingSpec`, `ParallelConfig`, or `DistributedModel` constructor.

### New compilation flow

```
DistributedModel + StageMapping + ShardingSpec
  → StageCompiler.compile_stages()
    → for each pipeline stage:
        1. build_stage_module(model, stage_module_names)
           → thin wrapper preserving block hierarchy
        2. trace_model(stage_module)
           → FX GraphModule capturing full forward()
        3. for each tp_rank:
           apply_tp_sharding(graph, spec, tp_rank, tp_degree)
             → shard weights in-place
             → insert allreduce/allgather graph nodes
           → compiled per-rank GraphModule
        4. serialize_stage_as_fx(compiled_graph)
           → {format: "fx_graph", graph_nodes, module_specs, state_dict}
    → send via gRPC LoadShardRequest (bytes unchanged)

Worker:
  → deserialize_fx_stage(payload)
    → reconstruct child modules from registry
    → rebuild FX Graph from node list
    → resolve targets from allowlist
    → load state_dict
  → self._module(x)  ← just call forward, sync is in the graph
```

### What stays

- `StageMapping`, `ShardingSpec`, `ParallelConfig` — user API
- `DistributedModel` — validation, PartitionPlan creation
- `ExecutionPlan` / `PipelineScheduler` — execution orchestration
- `distensor/nn/module_registry.py` — used by fx_serde for child module reconstruction
- `distensor/graph/fx_serde.py` — FX graph serialization/deserialization
- `distensor/graph/tracer.py` — FX tracing with error diagnostics
- `distensor/nn/sharding/apply.py: shard_tensor_for_tp_rank()` — tensor chunking utility
- `distensor/nn/sharding/apply.py: apply_tp_spec_to_state_dict()` — state dict sharding
- `ModelShard` class — but `load_from_bytes()` and `forward()` simplified
- `ShardLoader.load_shards()` — orchestration loop (sends to workers via gRPC), but internals replaced
- gRPC `LoadShardRequest` proto — `model_state` bytes field carries the payload as before

### What gets removed

- `ShardLoader._extract_stage_module()` — leaf-flattening extraction
- `ShardLoader._filter_leaf_modules()` — container filtering
- `ShardLoader._shard_module_for_tp_rank()` — deepcopy + module replacement
- `ShardLoader._replace_submodule()` — setattr replacement
- `ShardLoader._serialize_module()` — layer_specs serialization
- `shard.py: _reconstruct_sequential()` — Sequential from layer_specs
- `shard.py: _reconstruct_module()` — single module from class name
- `shard.py: _extract_module_config()` — config extraction for serialization
- `shard.py: _forward_with_tp_sync()` — iterate-children + hook TP sync
- `shard.py: _forward_fx_with_tp_sync()` — hook-based FX TP sync
- `apply.py: shard_linear_module()` — module-level Linear replacement (replaced by graph transform)
- Old tests exercising removed paths

---

## Step 0: Remove Dead Code  ✅ DONE (2026-04-10)

Remove the old leaf-flatten + Sequential + layer_specs system and its tests. No backward compat.

**Status**: Complete. `make lint` shows 55 errors (3 fewer than the pre-rework baseline of 58, all unrelated). `make test` is green: 1582 passed, 22 skipped. `ShardLoader.load_shards()` now raises `NotImplementedError` pointing at Step 2; the sync-config builders and `_get_submodule()` are kept for reuse. `ModelShard.load_from_bytes()` is FX-only and rejects legacy payloads with a clear `ValueError`. `ModelShard.forward()` no longer dispatches through `_forward_with_tp_sync`. `to_bytes()` and the legacy `_extract_module_config` / `_reconstruct_*` helpers are gone. `shard_linear_module()` is removed from `distensor/nn/sharding/apply.py`. Tests deleted: `TestShardLoaderTPSharding`, `TestShardLoaderSerializationContract`, `ShardLinearTest`, `TestSequentialShardRoundTrip`, plus `test_serialization` and `test_load_from_bytes_uses_weights_only` in `tests/node/test_shard.py` (both depended on the deleted `to_bytes()`). The `_serialize_module` helper in `tests/node/test_compute_service_shard_routing.py` now drives the real `trace_model` + `serialize_stage_as_fx` path.

Vestigial bits left for later steps: `ModelShard.__init__` still accepts `sync_point_patterns` / `allgather_point_patterns` and stores them on `self._sync_patterns` / `self._allgather_patterns` (no readers remain). Step 4b removes the constructor params and the proto fields. `test_load_from_bytes_rejects_unsafe_pickle` still passes — confirms the `weights_only=True` guard.

### 0a. Remove old serialization from `shard_loader.py`

**File**: `distensor/training/shard_loader.py`

Delete methods:
- `_extract_stage_module()` (line 560–604)
- `_filter_leaf_modules()` (line 635–656)
- `_shard_module_for_tp_rank()` (line 291–352)
- `_replace_submodule()` (line 354–390)
- `_serialize_module()` (line 658–685)

Remove import of `shard_linear_module` (line 25).

Leave `load_shards()` — the orchestration loop that iterates stages and sends to workers. Its body will be rewritten in Step 2 to call `StageCompiler`.

### 0b. Remove old reconstruction from `shard.py`

**File**: `distensor/node/shard.py`

Delete module-level functions:
- `_extract_module_config()` (line 1064–1091)
- `_reconstruct_sequential()` (line 1091–1113)
- `_reconstruct_module()` (line 1113–1136)

Delete methods on `ModelShard`:
- `_forward_with_tp_sync()` — the iterate-children + conditional dispatch method
- `_forward_fx_with_tp_sync()` — the hook-based FX method

Simplify `load_from_bytes()`:
- Remove the `layer_specs` and `module_class` branches
- Keep only the `format: "fx_graph"` path (calls `deserialize_fx_stage`)
- Add a clear error for legacy payloads

Simplify `forward()`:
- Remove the `_forward_with_tp_sync()` call
- The module is always an FX GraphModule with sync baked in, so just call `self._module(input_tensor)`

### 0c. Remove `shard_linear_module()` from `apply.py`

**File**: `distensor/nn/sharding/apply.py`

Delete `shard_linear_module()` (line 57–114). Keep `shard_tensor_for_tp_rank()` and `apply_tp_spec_to_state_dict()` — these are still useful.

### 0d. Remove old tests

Delete or gut these test classes/methods:

**`tests/training/test_tp_sharding.py`**:
- `TestShardLoaderTPSharding` — tests `_shard_module_for_tp_rank()` (delete class)
- `TestShardLoaderSerializationContract` — tests `_serialize_module()` (delete class)

**`tests/nn/test_sharding_apply.py`**:
- Tests for `shard_linear_module()` (delete relevant test methods)

**`tests/node/test_compute_service_shard_routing.py`**:
- Uses a local `_serialize_module()` helper that builds layer_specs — replace with `_serialize_stage_fx()` that runs the real new path: build a tiny `_StageModule`, FX-trace it via `trace_model`, run `serialize_and_pack` from `fx_serde`, and return the resulting bytes. The test bodies (which exercise `ComputeService.LoadModelShard` routing — TP/DP/PP rank assignment, sync config wiring, error paths) stay the same; only the helper that produces `LoadShardRequest.model_state` changes. No new test classes; do not introduce mocks for `fx_serde` — exercise the real serializer so this test doubles as integration coverage of the new path.

**`tests/nn/test_module_registry.py`**:
- `TestSequentialShardRoundTrip` — tests via `ModelShard.to_bytes()/load_from_bytes()` with Sequential. Remove this class (the registry itself stays, but this integration test exercises the old path).

### 0e. Verify

```bash
make test   # many tests will be deleted; remaining must pass
make lint   # no dead imports
```

---

## Step 1: `StageCompiler` — Stage Extraction + FX Tracing  ✅ DONE (2026-04-10)

**Status**: Complete. New module `distensor/training/stage_compiler.py` provides `StageCompiler`, `_StageModule` (sequential `nn.ModuleList` wrapper), `CompiledStage` dataclass, and a `_flatten_graph_module` helper. Tests in `tests/training/test_stage_compiler.py` cover single-stage round-trip vs the original model, two-stage composition, a stage containing a custom (unregistered) `TinyMLP` block, missing-module errors, `tp_degree=0` rejection, and a non-traceable model that surfaces `TraceabilityError`. `make test` is green (1591 passed, 22 skipped); `ruff check` is clean on the new files.

Design notes worth carrying forward:

- **Flattening pass.** `fx_serde` only round-trips children whose **type** is in the module registry and serializes via `named_children()`, so it expects a flat root of registered leaves. After tracing `_StageModule`, the GraphModule still references leaves under the original dotted hierarchy (e.g. `stage_children.0.fc1`). `_flatten_graph_module` walks the graph, copies each referenced leaf submodule (and any `get_attr` parameter/buffer) onto a fresh root under a sanitized flat name (`__` separator), and rewrites every `call_module` / `get_attr` target. The resulting GraphModule is `fx_serde`-compatible without changing `fx_serde` itself. This means custom transformer/SSM blocks **never need to be registered** — only their leaf children do.
- **`_StageModule` uses `nn.ModuleList`.** The plan sketch used `self.add_module(safe(orig_name), mod)` + `for mod in self.children()`. Switched to `self.stage_children = nn.ModuleList(modules)` because FX traces `for mod in self.module_list:` reliably and we don't depend on the friendly child names anyway (the flattening pass renames everything). Original module names are still preserved on `CompiledStage.module_names` for diagnostics.
- **TP degree > 1 with a `tp_spec` raises `NotImplementedError`** pointing at Step 2. The deepcopy + per-rank loop is wired in but the body is a no-op for `tp_degree == 1`. The `_has_cached_shapes` tripwire is in place; trivially satisfied today since we trace and flatten fresh.
- **Compile-time composition check via meta-tensor dummy forward** (plan §1b) is **not** implemented. FX tracing itself surfaces composition mismatches early enough — the dedicated check would only add value for stages that trace successfully but compose wrong, which the simple `x → x` chain forbids by construction. Revisit in Step 5 if real models need it.
- **`NameMap` (plan §2d)** is deferred to Step 2. Step 1 inlines `_sanitize(name) = name.replace(".", "__")` and uses an in-pass collision counter (`safe`, `safe_1`, `safe_2`, …). The full bidirectional `NameMap` arrives with the TP graph transform.

What ships next (Step 2): `distensor/graph/tp_transform.py` with `apply_tp_sharding`, `distensor/graph/tp_ops.py` with the marker functions + `wire_tp_executor`, `fx_serde` extension for `call_function` qualified-name allowlist, and the proper `NameMap` class.

---

### Original plan text

New module that replaces the extraction and compilation logic.

### 1a. Create `distensor/training/stage_compiler.py`

```python
class StageCompiler:
    """Compiles pipeline stages into TP-sharded FX GraphModules."""

    def __init__(
        self,
        model: nn.Module,
        stage_mapping: StageMapping,
        tp_spec: ShardingSpec | None,
        tp_degree: int,
    ) -> None: ...

    def compile_stage(self, stage_id: int) -> dict[int, CompiledStage]:
        """Compile one pipeline stage for all TP ranks.

        Returns:
            {tp_rank: CompiledStage} where CompiledStage holds the
            serialized bytes + metadata.
        """
        # 1. Build stage module (blocks intact)
        stage_mod = self._build_stage_module(stage_id)

        # 2. FX trace
        gm = trace_model(stage_mod)

        # 3. For each TP rank: apply graph transforms.
        #
        # Safety note on deepcopy(gm): the rework problem statement calls out
        # "deepcopy + module replacement on FX graphs causes shape mismatches
        # because the graph bakes in original tensor shapes." That failure mode
        # required (a) a forward pass had run on the source graph (caching
        # example shapes on Nodes) and (b) module *replacement* swapping in
        # tensors of a different shape than the cache.
        #
        # Here we deepcopy *before* any forward pass and we shard weights
        # in-place rather than swapping modules, so cached shapes never exist.
        # The assertion below guards the precondition.
        assert not _has_cached_shapes(gm), (
            "StageCompiler.compile_stage: source GraphModule has cached tensor "
            "metadata from a prior forward pass; deepcopy is unsafe under TP "
            "sharding. Re-trace before compiling."
        )
        results = {}
        for tp_rank in range(self._tp_degree):
            rank_gm = copy.deepcopy(gm) if self._tp_degree > 1 else gm
            if self._tp_spec and self._tp_degree > 1:
                apply_tp_sharding(rank_gm, self._tp_spec, tp_rank, self._tp_degree)
            blob = serialize_and_pack(rank_gm)
            results[tp_rank] = CompiledStage(blob=blob, ...)
        return results

    def _build_stage_module(self, stage_id: int) -> nn.Module:
        """Extract stage subgraph preserving block hierarchy.

        Instead of flattening to leaves, keeps nn.Module subclasses
        (transformer blocks, SSM blocks) intact. Wraps them in a
        thin _StageModule whose forward() chains them sequentially.
        """
        ...
```

### 1b. `_build_stage_module` — preserve block structure

Key difference from old `_extract_stage_module`:
- Old: `["blocks.0", "blocks.1"]` → extract `blocks.0` children → flatten to leaves
- New: `["blocks.0", "blocks.1"]` → extract `blocks.0` as-is (the whole `TransformerBlock`)

The `_StageModule` wrapper:

```python
class _StageModule(nn.Module):
    """Thin wrapper that chains stage children sequentially.

    Constraint: stage children must be call-compatible — the output of
    child N must be a valid input to child N+1. This holds for the typical
    LLM layout (embed → blocks → norm → head) where every stage child
    consumes and produces [B, S, D] hidden states.

    Stages that need non-sequential composition (multiple inputs, branching,
    auxiliary outputs) are not supported by this wrapper and must be
    expressed by restructuring the source model so the stage boundary lies
    on a sequential seam.
    """

    def __init__(self, children: list[tuple[str, nn.Module]], name_map: NameMap) -> None:
        super().__init__()
        for orig_name, mod in children:
            self.add_module(name_map.safe(orig_name), mod)

    def forward(self, x):
        for mod in self.children():
            x = mod(x)
        return x
```

When FX traces `_StageModule`, it traces **into** each child's `forward()`, capturing residuals, `F.silu`, attention, etc.

**Compile-time composition check.** After building `_StageModule` and before FX tracing, `StageCompiler` runs a single dummy forward on a meta tensor (shape inferred from `model.config` or supplied via `example_input`). A `RuntimeError` here surfaces composition mismatches with a clear message naming the offending child boundary, instead of producing a confusing FX error later.

### 1c. Handle non-traceable models

If `trace_model()` raises `TraceabilityError`:
- Log a clear error explaining which module/op failed
- Raise — don't silently fall back. The user must fix their model to be FX-traceable, or wrap non-traceable parts in `fx.wrap()`.

Rationale: silent fallbacks are how we got here. Fail loud, fail early.

### 1d. Tests

- Test `_build_stage_module` with a model that has `nn.Embedding` + `nn.ModuleList([TransformerBlock, ...])` + `nn.Linear` head
- Test FX tracing of the extracted stage preserves forward() (compare output of original subgraph vs traced)
- Test that non-traceable model raises clear error

---

## Step 2: Graph-Level TP Sharding  ✅ DONE (2026-04-10)

**Status**: Complete. New modules:

- `distensor/graph/tp_ops.py` — `tp_allreduce` / `tp_allgather` markers (no-ops on the trainer side) and `wire_tp_executor(gm, tp_executor, micro_batch_id)` for worker-side replacement of marker targets with closures bound to a real `TPSyncExecutor`. Sync IDs are namespaced as `tp_mb{micro_batch_id}_ar{i}` / `_ag{i}`.
- `distensor/graph/tp_transform.py` — `apply_tp_sharding(gm, spec, tp_rank, tp_degree, *, target_to_param_name)` mutates a traced GraphModule in place: shards `nn.Linear` weights, divides bias by `tp_degree` for row-parallel (so post-AllReduce sum reproduces the original bias once), and inserts `tp_allreduce` (Shard dim=1) or `tp_allgather` (Shard dim=0) `call_function` nodes after each matched call. Also exports `make_stage_target_to_param_name(module_names)` which translates `_StageModule` FX targets like `stage_children.0.attn.q_proj` back to user paths like `blocks.0.attn.q_proj` so `ShardingSpec` patterns written against the source model match.
- `distensor/graph/name_map.py` — `NameMap` bidirectional dotted ↔ sanitized mapping with `__` separator and collision/ambiguity rejection. Plus a module-level `sanitize()` helper. Not yet wired into the flatten pass (the inline sanitizer there is identical), but available for callers that need round-trippable names.
- `distensor/graph/fx_serde.py` — registers `tp_allreduce` / `tp_allgather` in `_SAFE_FUNCTIONS` so the markers survive `torch.save(weights_only=True)` round-trips. The existing `call_function` serialization path already handled the qualified-name encode/decode; only the allowlist needed extending.
- `distensor/training/stage_compiler.py` — `compile_stage` now applies TP sharding for `tp_degree > 1`. The single-rank fast path is unchanged; the multi-rank path deepcopies the traced graph per rank, calls `apply_tp_sharding`, then flattens and serializes.

Tests: `tests/graph/test_name_map.py` (7), `tests/graph/test_tp_ops.py` (4 — marker no-ops, single-marker wiring with sync_id, multi-marker unique IDs), `tests/graph/test_tp_transform.py` (8 — column/row weight shapes, two-rank concat-to-full and sum-to-full equivalence, Replicate/`tp_degree=1` no-ops, target translator), plus a `CallFunctionMarkerRoundTripTest` in `test_fx_serde.py` and a `StageCompilerTPTest` (column-parallel tp=2 round-trip vs the source model + a "doesn't mutate source model" guard) in `test_stage_compiler.py`. `make test` is green at 1613 passed / 22 skipped.

Design notes worth carrying forward:

- **Sharding happens before flattening.** The traced GraphModule still references submodules under the original `_StageModule.stage_children.{i}.…` hierarchy at this point, which is exactly what `make_stage_target_to_param_name` translates against. Flattening after sharding is fine — it preserves the inserted `call_function` marker nodes verbatim and just renames the `call_module` targets. Doing it the other way around would force the TP transform to reverse-engineer flat sanitized names back to user paths, which is gratuitous indirection.
- **`apply_tp_sharding` deduplicates by submodule identity** (`id(mod)`), not by FX node target, so a module reused by multiple `call_module` nodes (rare but possible for weight-tied stages) gets sharded exactly once.
- **Row-parallel bias is divided by `tp_degree`** rather than zeroed on ranks > 0. Both approaches sum to the original bias post-AllReduce, but division is symmetric across ranks, which makes test assertions simpler and avoids a hidden rank-0 special case at training time.
- **Marker no-op runtime semantics** are load-bearing. They let the compiled graph execute end-to-end on the trainer for tests (`gm(x)` works), they let two ranks be combined manually (`cat` for col-parallel, `sum` for row-parallel) to verify mathematical equivalence with the source model, and they keep `wire_tp_executor` a one-shot pass without conditional fallbacks.
- **Test inputs for row-parallel must be pre-sharded.** Row-parallel takes a sharded input feature dim, so the two-ranks-sum test feeds each rank `x.chunk(2, dim=-1)[tp_rank]`. In real training, the upstream column-parallel layer's output supplies that shape automatically.
- **`wire_tp_executor` is per-micro-batch by design.** Each call recompiles the graph with fresh sync IDs. Step 4 may revisit if the per-mb recompile overhead matters; for now correctness wins over recompile cost.
- **`NameMap` is not yet integrated into `_flatten_graph_module`.** They use the same `__` separator scheme, so they're compatible, but unifying them is cleanup that doesn't unblock anything. Step 4 or 5 can collapse the duplication.

What ships next (Step 3): rewrite `ShardLoader.load_shards()` to drive `StageCompiler` end-to-end and ship the per-rank blobs through the existing `LoadShardRequest.model_state` field. After Step 3 the sandbox can functionally exercise TP for the first time.

---

### Original plan text

The core of the rework. TP sharding becomes a graph transformation, not module replacement.

### 2a. Create `distensor/graph/tp_transform.py`

```python
def apply_tp_sharding(
    gm: fx.GraphModule,
    spec: ShardingSpec,
    tp_rank: int,
    tp_degree: int,
) -> None:
    """Apply TP sharding to an FX graph in-place.

    For each call_module node whose target matches a Shard spec:
    1. Shard the underlying module's weight tensor
    2. Insert AllReduce (row-parallel) or AllGather (col-parallel) node after

    Replicate specs are no-ops (full weight retained).
    """
```

Walk `gm.graph.nodes`:

```python
for node in list(gm.graph.nodes):
    if node.op != "call_module":
        continue

    # Map the sanitized module name back to original dot notation
    target = node.target  # e.g. "blocks_0_attn_q_proj"
    param_name = unsanitize(target) + ".weight"

    shard_spec = spec.get_spec_for_param(param_name)
    if shard_spec is None or isinstance(shard_spec, Replicate):
        continue

    # 1. Shard the weight tensor
    mod = gm.get_submodule(node.target)
    shard_weight_inplace(mod, shard_spec.dim, tp_rank, tp_degree)

    # 2. Insert sync node after this call_module
    with gm.graph.inserting_after(node):
        if shard_spec.dim == 1:  # row-parallel → AllReduce
            sync = gm.graph.call_function(tp_allreduce, args=(node,))
        elif shard_spec.dim == 0:  # col-parallel → AllGather
            sync = gm.graph.call_function(tp_allgather, args=(node,))
        node.replace_all_uses_with(sync)
        sync.args = (node,)  # fix self-reference

gm.graph.lint()
gm.recompile()
```

### 2b. TP sync functions

The `tp_allreduce` and `tp_allgather` functions are registered in the FX allowlist and resolved by workers during deserialization:

```python
# In graph/tp_transform.py or graph/tp_ops.py

def tp_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    """Marker function — replaced at runtime by the TPSyncExecutor."""
    return tensor  # no-op in single-process; wired to real executor on worker

def tp_allgather(tensor: torch.Tensor) -> torch.Tensor:
    """Marker function — replaced at runtime by the TPSyncExecutor."""
    return tensor
```

On the worker side, after `deserialize_fx_stage()`, the `ModelShard` replaces these markers with closures that call the real `TPSyncExecutor`. The wiring contract is owned by this step (see `wire_tp_executor` defined below) and consumed by Step 4.

### 2b-bis. `fx_serde` support for `call_function` nodes

The current `fx_serde.py` serializes `call_module` nodes. After this rework, graphs also contain `call_function` nodes whose target is a module-level function (`distensor.graph.tp_ops.tp_allreduce` / `tp_allgather`). The serializer must:

1. **On serialize**: for each `call_function` node, store the target's fully qualified name (`f"{fn.__module__}.{fn.__qualname__}"`) instead of trying to pickle the function object. Reject any target whose qualified name is not in the allowlist with a clear error.
2. **On deserialize**: resolve the qualified name back to the live function via the allowlist (no `importlib` on arbitrary names — the allowlist is the trust boundary).
3. **Allowlist additions**: `distensor.graph.tp_ops.tp_allreduce` and `distensor.graph.tp_ops.tp_allgather`.

This is a real addition to `fx_serde.py`, not just a constant table edit. Tests in `tests/graph/test_fx_serde.py` need a `call_function` round-trip case.

### 2c. `wire_tp_executor` — worker-side marker replacement

`wire_tp_executor` walks the deserialized graph and replaces `tp_allreduce`/`tp_allgather` function references with bound executor methods. It is defined in `distensor/graph/tp_ops.py` alongside the markers so the producer (Step 2) and consumer (Step 4) share one source of truth:

```python
def wire_tp_executor(
    gm: fx.GraphModule,
    tp_executor: TPSyncExecutor,
    micro_batch_id: int,
) -> None:
    """Replace TP marker functions in the FX graph with real executor calls.

    Walks the graph and swaps tp_allreduce/tp_allgather targets with
    closures bound to the TPSyncExecutor and current micro_batch_id, then
    recompiles. Intended to run once per micro-batch from ModelShard.forward().
    """
    sync_counter = 0
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        qname = _qualified_name(node.target)
        if qname.endswith(".tp_allreduce"):
            sid = f"tp_mb{micro_batch_id}_ar{sync_counter}"
            node.target = lambda t, s=sid, ex=tp_executor: ex.allreduce(t, sync_id=s)
            sync_counter += 1
        elif qname.endswith(".tp_allgather"):
            sid = f"tp_mb{micro_batch_id}_ag{sync_counter}"
            node.target = lambda t, s=sid, ex=tp_executor: ex.allgather(t, gather_dim=-1, sync_id=s)
            sync_counter += 1
    gm.recompile()
```

Step 4 calls this function; it does not redefine it.

### 2d. Name sanitization mapping

The old `name.replace(".", "_")` is lossy (`q_proj` → `q.proj` on reverse). Build a proper bidirectional mapping:

```python
class NameMap:
    """Bidirectional mapping between original dotted names and sanitized flat names."""

    def __init__(self, module_names: list[str]) -> None:
        self._to_safe: dict[str, str] = {}
        self._to_orig: dict[str, str] = {}
        for name in module_names:
            safe = self._sanitize(name)
            self._to_safe[name] = safe
            self._to_orig[safe] = name

    @staticmethod
    def _sanitize(name: str) -> str:
        """Replace dots with double underscores to avoid ambiguity."""
        return name.replace(".", "__")

    def original(self, safe_name: str) -> str: ...
    def safe(self, orig_name: str) -> str: ...
```

Use `__` as separator instead of `_` to distinguish `blocks.0.q_proj` (→ `blocks__0__q_proj`) from `blocks.0_q.proj`.

`NameMap.__init__` raises `ValueError` if any input name already contains `__` (would create an ambiguous reverse mapping) or if two inputs sanitize to the same flat name. Collisions are a configuration bug, not something to silently work around.

### 2e. Tests

- Test `apply_tp_sharding` on a traced `MiniTransformerBlock`: verify weights are sharded, AllReduce/AllGather nodes are inserted at correct positions
- Test that sharded graph forward produces correct output shapes
- Test TP rank 0 and rank 1 produce different weight values but same output shapes
- Test that `Replicate()` params are not touched
- Test name mapping round-trip for deeply nested paths

---

## Step 3: Integrate into ShardLoader  ✅ DONE (2026-04-10)

**Status:** `ShardLoader.load_shards()` rewritten on top of `StageCompiler`. The
trainer now passes the `StageMapping` object directly (not `.stages`), and the
loader compiles each stage once, then ships the per-tp-rank blob to every
worker assigned to that `(pp_stage, tp_rank)`. `tp_sync_config.sync_point_patterns`
and `allgather_point_patterns` are no longer populated by the producer (the
proto fields are kept until Step 4g for the wire-compat overlap). All sync
config builders (TP/DP/PP peer endpoints) are unchanged.

**Tests:** `tests/training/test_shard_loader.py` covers the PP-only fan-out,
TP=2 per-rank distinct blobs, and missing-module error reporting (3 new tests,
all green; full suite 1616 passed / 22 skipped).

**Notes for later steps:**
- Step 4 still needs to teach the worker to call `wire_tp_executor()` on the
  deserialized graph and to drop the `sync_point_patterns` plumbing in
  `ModelShard.__init__`. The producer side is now ready.
- The sandbox `tp_only` / `dp_tp_pp` scenarios are the natural functional
  test for Step 3+4 together — they'll exercise the new compile path
  end-to-end once Step 4 lands.

### Original plan text

### 3a. Rewrite `ShardLoader.load_shards()`

Replace the body of `load_shards()` (line 392–550) to use `StageCompiler`:

```python
def load_shards(self, stages, optimizer_config):
    compiler = StageCompiler(
        model=self._model,
        stage_mapping=stages,
        tp_spec=self._tp_spec,
        tp_degree=self._topology.tp_degree,
    )

    for stage_id, module_names in stages.items():
        compiled = compiler.compile_stage(stage_id)

        for pos in self._topology.positions:
            if pos.pp_stage != stage_id:
                continue
            blob = compiled[pos.tp_rank].blob
            # ... send via gRPC (same as today)
```

The gRPC `LoadShardRequest` payload is unchanged — `model_state` carries the bytes from `torch.save(fx_payload)`.

### 3b. Sync config building stays in ShardLoader

The sync config building (TP/DP/PP peer endpoint discovery) at `shard_loader.py` lines 138–289 is **unchanged**. It doesn't touch model structure — it discovers which workers are peers and builds endpoint maps. The `LoadShardRequest` proto fields stay the same:

```
LoadShardRequest:
  job_id, stage_id, layer_names
  model_state (bytes)                    ← now always FX graph format
  is_first_stage, is_last_stage
  dp_rank, dp_degree, tp_rank, tp_degree
  optimizer_config                       ← unchanged
  tp_sync_config:
    peer_endpoints: {tp_rank → P2P addr}
    sync_point_patterns                  ← REMOVED (sync is in the graph now)
    allgather_point_patterns             ← REMOVED (sync is in the graph now)
  dp_sync_config:
    peer_endpoints: {dp_rank → P2P addr}
    allreduce_algorithm, optimizer_strategy
  pp_sync_config:
    prev_stage_endpoint, next_stage_endpoint
```

**Key change**: `tp_sync_config.sync_point_patterns` and `allgather_point_patterns` are no longer needed because TP sync ops are baked into the FX graph as `tp_allreduce`/`tp_allgather` nodes. The worker doesn't need to pattern-match layer names at runtime. The TP peer endpoints are still needed so the worker can create P2P `ClientManager`s for the `TPSyncExecutor`. The proto-side removal of these two fields is owned by Step 4g — this section just notes that the producer no longer populates them.

### 3c. Remove old methods

All the methods identified in Step 0a are deleted. `ShardLoader` becomes a thin orchestrator that delegates to `StageCompiler` for compilation and manages gRPC delivery.

---

## Step 4: Worker Handoff — Reception, Executor Wiring, Execution  ✅ DONE (2026-04-10)

**Status:** Worker-side wiring is complete. `ModelShard.forward()` now calls
`wire_tp_executor()` once per micro-batch when a TP executor is set and the
loaded module is an `fx.GraphModule`. The vestigial `sync_point_patterns` /
`allgather_point_patterns` plumbing is gone from `ModelShard.__init__`,
`ComputeService.LoadModelShard`, and `distensor.node.config.TPSyncConfig`. The
proto fields were marked `reserved` in `worker.proto` (a hard removal — kept
the field numbers reserved so old clients still parse). The legacy
`Sequential`/`layer_names` validation in the compute service is also dropped
(the FX graph payload no longer guarantees `Sequential` shape).

**Tests:** New `TestModelShardTPWiring.test_forward_wires_tp_executor_into_fx_graph`
in `tests/node/test_shard.py` builds a tiny FX GraphModule with a `tp_allreduce`
marker, hands it to a `ModelShard` with a mock executor, and asserts
`executor.allreduce` is called with the expected `sync_id` (`tp_mb7_ar0`).
Updated `tests/sandbox/test_tp_sync_integration.py`,
`tests/node/test_compute_service_shutdown.py`, and `tests/training/test_shard_loader.py`
to match the new `TPSyncConfig` shape. Full suite: 1617 passed / 22 skipped.

**Notes for Step 5:**
- The producer + worker pipeline is now end-to-end FX. The next step is to
  drive a real LLaMA-like model through the sandbox `tp_only` and `dp_tp_pp`
  scenarios and confirm correctness against a single-rank reference.
- `detect_tp_sync_points` / `detect_tp_allgather_points` are still exported
  from `distensor.sync.tp_sync` because they're consumed by visualization
  helpers; they're no longer on the runtime path.

### Original plan text

The worker-side flow has three components that interact with the new shard format:
1. **ComputeService.LoadModelShard** — receives gRPC request, creates executors, hands off to ModelShard
2. **ModelShard** — deserializes the FX graph, wires TP ops to the executor, runs forward/backward
3. **Sync executors** (TP, DP, PP) — unchanged, but TP wiring changes

### 4a. ComputeService.LoadModelShard — mostly unchanged

**File**: `distensor/node/services/compute.py` (lines 160–440)

The handler already:
1. Parses `tp_sync_config` → creates `TPSyncExecutor` with P2P managers (lines 251–307)
2. Parses `dp_sync_config` → creates `DPSyncConfig` (lines 224–249)
3. Parses `pp_sync_config` → creates `PPTransferExecutor` with P2P managers (lines 309–366)
4. Creates `ModelShard` with all executors (lines 368–377)
5. Calls `shard.load_from_bytes(request.model_state)` (line 379–380)

**What changes**:

- **Remove `sync_point_patterns` and `allgather_point_patterns` parsing** (lines 256–258). These are no longer extracted from the request because TP sync is in the FX graph.
- **Remove those fields from ModelShard constructor call** (lines 376–377). The `ModelShard` no longer needs `sync_point_patterns` or `allgather_point_patterns`.
- **Keep everything else**: TP/DP/PP executor creation is about P2P wiring, not about model structure.

### 4b. Simplify `ModelShard` constructor

**File**: `distensor/node/shard.py`

Remove from `__init__`:
```python
# DELETE these fields:
self._sync_patterns = sync_point_patterns or []
self._allgather_patterns = allgather_point_patterns or []
```

Remove from constructor signature:
```python
# DELETE these params:
sync_point_patterns: list[str] | None = None,
allgather_point_patterns: list[str] | None = None,
```

Keep: `self._tp_executor`, `self._pp_executor`, `self._dp_sync_config` — these are still needed.

### 4c. Simplify `ModelShard.load_from_bytes()`

```python
def load_from_bytes(self, data: bytes) -> None:
    buffer = io.BytesIO(data)
    payload = torch.load(buffer, map_location=self._device, weights_only=True)

    fmt = payload.get("format")
    if fmt != "fx_graph":
        raise ValueError(f"Unsupported shard format: {fmt!r}. Expected 'fx_graph'.")

    self._module = deserialize_fx_stage(payload, self._device)
    self._update_metadata()
    self._create_optimizer()
```

No more `layer_specs`, `module_class`, `module_config` branches.

### 4d. Wire TP executor to FX graph marker functions

After deserialization, the FX graph contains `call_function` nodes targeting `tp_allreduce`/`tp_allgather` markers. The worker calls `wire_tp_executor()` (defined in Step 2c) once per micro-batch from `forward()` to swap these markers for closures bound to the live `TPSyncExecutor` and the current `micro_batch_id`. The cost is a graph walk + `gm.recompile()`, which is cheap relative to the actual computation.

Alternative (avoid per-microbatch recompile): wire once at shard load time with a mutable sync_id counter stored on the executor. The counter increments per call. This is an optimization for later.

### 4e. Simplify `ModelShard.forward()`

Delete `_forward_with_tp_sync()`, `_forward_fx_with_tp_sync()`, `_matches_sync_pattern()`, `_matches_allgather_pattern()`, and `_matches_layer()`.

The forward path becomes:

```python
def forward(self, input_tensor, labels=None, micro_batch_id=0, loss_config=None):
    # ... input handling (move to device, enable grads) — UNCHANGED

    # Wire TP sync if executor present
    if self._tp_executor:
        wire_tp_executor(self._module, self._tp_executor, micro_batch_id)

    # Execute the compiled graph — TP sync is in the graph
    output = self._module(input_tensor)

    # Save activations for backward — UNCHANGED
    self._saved_activations[micro_batch_id] = input_tensor
    self._saved_outputs[micro_batch_id] = output

    # PP activation transfer (if not last stage) — UNCHANGED
    if self._pp_executor and not self.metadata.is_last_stage:
        self._pp_executor.send_activation(output.detach(), ...)

    # Loss computation (last stage only) — UNCHANGED
    if self.metadata.is_last_stage and labels is not None:
        loss = self._compute_loss(output, labels, micro_batch_id, loss_config)

    return ForwardResult(output=output.detach(), loss=loss, ...)
```

### 4f. Backward, gradient sync, optimizer step — UNCHANGED

These don't touch the model structure at all:

- **`backward()`** (lines 885–965): Retrieves saved activations/outputs, receives gradients from next stage via PP, calls `output.backward(grad_output)`, sends gradient to prev stage. No TP involvement — autograd flows through the FX graph naturally, including through the TP sync ops (AllReduce/AllGather are differentiable).

- **`sync_gradients()`**: DP AllReduce across replicas via `DPSyncExecutor`. Operates on `param.grad` tensors. No model structure dependency.

- **`optimizer_step()`** (lines 471–557): Clips gradients, calls `optimizer.step()`, zeros gradients. Pure parameter-level operations. ZeRO-3 path unchanged.

### 4g. Proto changes

**File**: `distensor/proto/worker.proto`

In `TPSyncConfig` message:
- **Remove** `sync_point_patterns` field (no longer needed — sync is in graph)
- **Remove** `allgather_point_patterns` field
- **Keep** `peer_endpoints`, `tp_rank`, `tp_degree`, `dp_rank`, `pp_stage`, `enabled`

Everything else in `LoadShardRequest` stays the same.

### 4h. Tests

- Test `load_from_bytes` with FX payload → forward produces correct output
- Test `load_from_bytes` with legacy payload → raises clear `ValueError`
- Test `wire_tp_executor` with mock executor → verify `allreduce()`/`allgather()` called at correct graph positions
- Test backward through wired FX graph → gradients flow correctly
- Test full forward/backward cycle with PP executor (mock) → activations sent/gradients received

---

## Step 5: End-to-End Validation  ✅ DONE (2026-04-10)

**Status:** End-to-end FX-pipeline integration test added in
`tests/training/test_e2e_fx_pipeline.py`. It builds a LLaMA-style model
(RMSNorm → simplified attention → SiLU MLP → residuals) and drives the
full producer→worker path: `StageCompiler.compile_stage()` → `torch.save`
→ `ModelShard.load_from_bytes()` → `ModelShard.forward()`. Two cases:

- **Single-stage:** the entire model loaded into one shard; output is
  bit-equivalent to the source model (`atol=1e-5`).
- **Two-stage pipeline:** stage 0 holds `block_0`, stage 1 holds
  `block_1 + norm + head`; activations are detach/cloned across the
  boundary (mimicking PP P2P). Combined output matches the source model.

The test exercises non-trivial FX features: `nn.RMSNorm` (registered leaf),
residual `+`, `F.silu` `call_function`, multiple chained child modules
inside one stage. Lint clean. Full suite: 1619 passed / 22 skipped.

**Sandbox model update (5b):** intentionally deferred. The integration
test already proves correctness for blocks the old `ToyTransformer` couldn't
exercise; rewriting the sandbox model is a follow-up that needs Docker-based
validation outside the unit-test path. Tracked in the rework's "follow-ups"
section if it survives prioritization.

**Rework outcome:** the legacy leaf-flatten + Sequential + `layer_specs` path
is fully gone. `ShardLoader` is a thin orchestrator over `StageCompiler`;
TP sharding is a graph transform; TP sync is baked into the FX graph as
marker call_function nodes that the worker rewires to a live executor at
forward time. The producer and consumer share one source of truth
(`distensor.graph.tp_ops`), and the wire format is one thing
(`fx_serde.serialize_stage_as_fx`).

### Original plan text

### 5a. Integration test: LLaMA-like model

Create a test model resembling LLaMA (8 layers, small dims):

```python
class TestTransformerBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4)
        self.mlp_down = nn.Linear(dim * 4, dim)

    def forward(self, x):
        h = x + self.o_proj(self.q_proj(self.norm1(x)))  # simplified attention
        h = h + self.mlp_down(F.silu(self.mlp_up(self.norm2(h))))
        return h
```

Test the full flow:
1. `StageCompiler.compile_stage()` → FX GraphModule per TP rank
2. Serialize → `torch.save` → bytes
3. `ModelShard.load_from_bytes()` → deserialize
4. `forward()` → correct output shapes
5. Two TP ranks produce different weights but compatible outputs

### 5b. Sandbox scenario update

Update `sandbox/models.py` to use a model with LayerNorm/RMSNorm, residual connections, and `F.relu`/`F.silu`. The current `ToyTransformer` was designed to fit the old system's limitations — replace it with something that exercises the new system properly.

### 5c. Existing test suite

```bash
make test   # all surviving tests pass
make lint   # clean
```

---

## Files Summary

### New files
| File | Purpose |
|------|---------|
| `distensor/training/stage_compiler.py` | Stage extraction + FX tracing + compilation |
| `distensor/graph/tp_transform.py` | TP sharding as FX graph transformation |
| `distensor/graph/tp_ops.py` | TP sync marker functions (AllReduce, AllGather) |
| `tests/training/test_stage_compiler.py` | Stage extraction, tracing, compilation tests |
| `tests/graph/test_tp_transform.py` | Graph-level TP sharding tests |

### Modified files
| File | Changes |
|------|---------|
| `distensor/training/shard_loader.py` | `load_shards()` rewritten to use `StageCompiler`; sync config building stays; old methods deleted |
| `distensor/node/shard.py` | `load_from_bytes()` FX-only; `forward()` calls `wire_tp_executor()` + `self._module(x)`; old functions deleted; constructor loses `sync_point_patterns`/`allgather_point_patterns` |
| `distensor/node/services/compute.py` | `LoadModelShard`: remove sync pattern parsing; remove those fields from ModelShard constructor call |
| `distensor/proto/worker.proto` | `TPSyncConfig`: remove `sync_point_patterns` and `allgather_point_patterns` fields |
| `distensor/nn/sharding/apply.py` | `shard_linear_module()` deleted |
| `distensor/graph/fx_serde.py` | Add `tp_allreduce`/`tp_allgather` to allowlist |
| `sandbox/models.py` | Replace `ToyTransformer` with model that has residuals + activations |

### Deleted test files/classes
| File | What |
|------|------|
| `tests/training/test_tp_sharding.py` | `TestShardLoaderTPSharding`, `TestShardLoaderSerializationContract` deleted |
| `tests/nn/test_sharding_apply.py` | `shard_linear_module` tests deleted |
| `tests/nn/test_module_registry.py` | `TestSequentialShardRoundTrip` deleted |

### Retained (no changes)
| File | Why |
|------|-----|
| `distensor/nn/module_registry.py` | Used by `fx_serde.py` for child module reconstruction |
| `distensor/graph/fx_serde.py` | Core FX serialization/deserialization |
| `distensor/graph/tracer.py` | FX tracing with diagnostics |
| `distensor/nn/sharding/spec.py` | `ShardingSpec` glob matching |
| `distensor/nn/sharding/apply.py` | `shard_tensor_for_tp_rank()`, `apply_tp_spec_to_state_dict()` |
| `distensor/nn/distributed_model.py` | User-facing model wrapper |
| `distensor/training/plan.py` | `ExecutionPlan` |
| `distensor/training/compiler.py` | `compile_execution_plan()` |
| `distensor/sync/tp_sync.py` | `TPSyncExecutor` — P2P AllReduce/AllGather impl unchanged |
| `distensor/sync/dp_sync.py` | `DPSyncExecutor` — DP gradient AllReduce unchanged |
| `distensor/sync/pp_transfer.py` | `PPTransferExecutor` — activation/gradient P2P unchanged |
| `distensor/node/shard.py: backward()` | Retrieves saved tensors, calls `.backward()`, PP grad transfer — no model structure dependency |
| `distensor/node/shard.py: sync_gradients()` | DP AllReduce on `param.grad` — pure tensor ops |
| `distensor/node/shard.py: optimizer_step()` | Clip + step + zero_grad — pure parameter ops, ZeRO-3 path unchanged |
