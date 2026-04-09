# Fix 1F1B pipeline schedule to use real steady-state interleaving

**Priority:** Medium
**Component:** `distensor/training/algorithms/pipeline.py`
**Labels:** `bug`, `training`, `pipeline`

## Problem

The current `OneFOneBCompiler` (`training/algorithms/pipeline.py:180-256`) emits a schedule that is labeled "1F1B" but is actually a simplified variant: forward-all-stages then backward-all-stages. This is essentially GPipe with a different label.

Real 1F1B (One Forward One Backward) has three phases:
1. **Warmup**: fill the pipeline with forward passes
2. **Steady state**: alternate 1 forward + 1 backward per stage (this is what reduces the bubble)
3. **Cooldown**: drain remaining backward passes

The current implementation skips the steady-state interleaving, which means it achieves the **same pipeline bubble as GPipe** — defeating the purpose of selecting 1F1B.

`plan/rework/thought-checkpoints.md:196` explicitly notes: "current 1F1B logic is a simplified forward-all-stages then backward-all-stages loop."

## Requirements

- `OneFOneBCompiler.compile()` emits ops with correct three-phase structure:
  - Warmup: `pp_degree - 1` forward passes to fill pipeline
  - Steady state: alternating forward/backward pairs
  - Cooldown: `pp_degree - 1` backward passes to drain
- Each stage sees exactly one forward and one backward per microbatch
- Dependencies: backward(stage, mb) depends on forward(stage, mb) AND backward(stage+1, mb)
- Correct microbatch ordering at each stage

## Expected schedule (pp_degree=4, num_microbatches=8)

```
Stage 0: F0 F1 F2 F3 | B0 F4 | B1 F5 | B2 F6 | B3 F7 | B4 B5 B6 B7
Stage 1: .. F0 F1 F2 | B0 F3 | B1 F4 | B2 F5 | B3 F6 | B4 F7 B5 B6 B7
Stage 2: .. .. F0 F1 | B0 F2 | B1 F3 | B2 F4 | B3 F5 | B4 F6 B5 F7 B6 B7
Stage 3: .. .. .. F0 | B0 F1 | B1 F2 | B2 F3 | B3 F4 | B4 F5 B5 F6 B6 F7 B7
```

## Acceptance criteria

- [ ] Warmup emits exactly `pp_degree - 1` forward ops before any backward
- [ ] Steady state alternates forward/backward correctly
- [ ] Cooldown drains all remaining backward ops
- [ ] Unit test: verify op counts per phase for various `(pp_degree, num_microbatches)`
- [ ] Unit test: dependency ordering is valid (no backward before required forward)
- [ ] Sandbox: pipeline bubble measurement shows improvement over GPipe
- [ ] No regression: existing 1F1B sandbox scenarios still pass

## Files to touch

- `distensor/training/algorithms/pipeline.py` — rewrite `OneFOneBCompiler.compile()`
- `distensor/training/runtime.py` — may need concurrent stage execution (stages don't all do the same op at the same time)
- `tests/training/test_pipeline_algorithms.py` — update/add 1F1B schedule tests

## References

- Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism" (2019)
- Narayanan et al., "Memory-Efficient Pipeline-Parallel DNN Training" (2019) — 1F1B (PipeDream-Flush)
- Current simplified impl: `training/algorithms/pipeline.py:180-256`
- Plan context: `plan/rework/thought-checkpoints.md` Phase 3
