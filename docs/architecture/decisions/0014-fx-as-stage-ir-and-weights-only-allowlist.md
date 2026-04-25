# ADR 0014: FX as Stage IR and `weights_only` Allowlist as Trust Boundary

- **Status:** Accepted
- **Date:** 2026-04-25
- **Deciders:** core / training-stack

## Context

The driver-mediated execution model
([ADR-0001](0001-driver-mediated-execution.md)) ships compiled stages
from the trainer process to remote workers. Workers are untrusted
consumer machines; the trainer is the user's process. We need a
cross-process IR that (a) preserves PyTorch autograd semantics,
(b) survives serialization across a network, and (c) does not let a
compromised hub or peer execute arbitrary code on a worker. Combined
with the immutable-plan rule ([ADR-0005](0005-immutable-execution-plans.md)),
the IR is also the artifact stored in `ExecutionPlan` fields.

## Decision

1. **PyTorch FX as the IR.** Stages are `torch.fx.GraphModule`s. The
   compiler in `distensor/training/stage_compiler.py` traces the full
   model once, partitions the graph by stage assignment, deepcopies the
   per-stage subgraph for each TP rank, applies `apply_tp_sharding`,
   then flattens (`_flatten_graph_module`) before serialization.
2. **`torch.save` with `weights_only=True` for serialization.**
   `serialize_stage_as_fx` in `distensor/graph/fx_serde.py` produces a
   payload that the worker reconstructs under `torch.load(...,
   weights_only=True)`. This blocks pickle-based code execution at
   load time.
3. **Closed `_SAFE_FUNCTIONS` allowlist.** The `call_function` targets
   in the serialized graph are looked up by qualified name against
   `_SAFE_FUNCTIONS` in `fx_serde.py`. Anything not in the allowlist
   refuses to deserialize, with an error that points the contributor
   at the allowlist itself.

## Consequences

### Positive

- Worker security boundary is mechanical: a malicious or buggy
  trainer cannot trick a worker into running an arbitrary callable.
  The check is at deserialization, not execution.
- Reuses the PyTorch ecosystem (autograd, dispatcher, dtype
  promotion). No bespoke autograd implementation to maintain.
- FX is the same IR PyTorch's own compiler stack uses for graph
  transforms, so optimizations like the col→row fusion
  ([ADR-0012](0012-tp-col-row-fusion.md)) are natural graph rewrites.

### Negative

- The allowlist must be edited whenever a new op is needed. False
  negatives surface as a deserialization error on the worker — a
  developer ergonomics tax, but a deliberate one (the alternative is
  trusting the wire).
- FX's symbolic tracer struggles with data-dependent control flow and
  some dynamic-shape constructs. Models that fail to trace need to be
  rewritten with `torch.fx.wrap` boundaries or refactored.
- We are coupled to FX's stability. A breaking FX change in a future
  PyTorch release forces a stage-IR migration.

### Neutral

- Wire format is `torch.save` blobs, not protobuf. Schema lives in
  `serialize_stage_as_fx` / `deserialize_stage_from_fx`; if we ever
  need cross-language workers we would re-evaluate.

## Alternatives considered

- **TorchScript.** Rejected: serialization is fragile across PyTorch
  versions, the surface area (full Python subset) is much larger than
  what the allowlist needs to cover, and TorchScript is itself in
  maintenance mode upstream.
- **ONNX.** Rejected: training-side ops (autograd-aware custom kernels,
  tensor-parallel collectives, our own markers in
  `distensor/graph/tp_ops.py`) are not well covered by ONNX, and
  round-tripping autograd through ONNX is not a supported workflow.
- **Custom protobuf IR.** Rejected: reinvents a wheel PyTorch already
  ships, and we would have to re-implement the parts of FX our graph
  transforms depend on (node iteration, users/uses tracking,
  `call_function` / `call_module` / `call_method` distinction).

## References

- Code: `distensor/graph/fx_serde.py` (`_SAFE_FUNCTIONS`,
  `serialize_stage_as_fx`).
- Code: `distensor/training/stage_compiler.py`
  (`StageCompiler`, `_flatten_graph_module`).
- Code: `distensor/graph/tracer.py` (`trace_model`).
- Related ADRs: [0001](0001-driver-mediated-execution.md),
  [0005](0005-immutable-execution-plans.md).
