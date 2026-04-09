# Implement interleaved 1F1B pipeline schedule

**Priority:** High
**Component:** `distensor/training/algorithms/pipeline.py`
**Labels:** `feature`, `training`, `pipeline`

## Problem

`InterleavedCompiler` is registered in the algorithm registry (`pipeline.py:300`) and selectable via `ParallelConfig(pipeline_schedule="interleaved")`, but `compile()` raises `NotImplementedError` at line 292:

```
"Interleaved pipeline schedule is not yet implemented; use 'gpipe' or '1f1b'"
```

Users who select `"interleaved"` get a compile-time crash with no prior warning from config validation. CLAUDE.md lists it as a supported schedule.

## Context

Interleaved 1F1B (from the Megatron-LM paper) assigns multiple virtual stages per device and interleaves their forward/backward ops to reduce the pipeline bubble. It's the highest-throughput pipeline schedule for large PP degrees.

The existing `OneFOneBCompiler` is itself simplified (forward-all-stages then backward-all, no true steady-state interleaving) — see TODO #7.

## Requirements

- `InterleavedCompiler.compile()` emits a valid `list[StepOp]` with:
  - Multiple virtual stages per physical device
  - Interleaved forward/backward ops across virtual stages
  - Correct dependency ordering (no backward before its forward completes)
  - Warmup, steady-state, and cooldown phases
- Validation: `num_microbatches >= 2 * pp_degree` (standard Megatron constraint)
- Works with existing TP-sharded PP boundaries (per-`tp_rank` routing)

## Acceptance criteria

- [ ] `InterleavedCompiler.compile()` returns ops without raising
- [ ] Unit test: verify op sequence invariants (dependency order, warmup/steady/cooldown counts)
- [ ] Unit test: `num_microbatches < 2 * pp_degree` raises `ConfigurationError`
- [ ] Sandbox scenario: `dp_tp_pp` with `pipeline_schedule="interleaved"` trains without error
- [ ] Pipeline bubble is measurably smaller than GPipe for `pp_degree >= 4`

## Files to touch

- `distensor/training/algorithms/pipeline.py` — replace `NotImplementedError` with real compiler
- `tests/training/test_pipeline_algorithms.py` — add interleaved tests
- `sandbox/scenarios/` — add or extend a scenario for interleaved

## References

- Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (2021), Section 3
- Current simplified 1F1B: `training/algorithms/pipeline.py:180-256`
- Plan context: `plan/rework/thought-checkpoints.md` Phase 3
