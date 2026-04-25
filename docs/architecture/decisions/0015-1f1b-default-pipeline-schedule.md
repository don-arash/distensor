# ADR 0015: 1F1B as Default Pipeline Schedule

- **Status:** Accepted
- **Date:** 2026-04-25
- **Deciders:** core / training-stack

## Context

Pipeline-parallel execution trades activation memory against pipeline
bubble. The standard candidates are GPipe (all-forward then
all-backward, large activation peak), 1F1B (Narayanan et al., 2021 —
interleaved forward/backward, smaller peak), Interleaved 1F1B (virtual
chunks, smaller bubble at the cost of more cross-stage transfers),
Chimera, and Zero-Bubble. For the heterogeneous consumer-compute target
the binding constraint is per-worker memory, not bubble fraction.

## Decision

1. **1F1B is the default.** `PipelineSchedule.ONE_F_ONE_B` is the
   default value of `TrainingConfig.pipeline_schedule`
   (`distensor/core/config.py`).
2. **Pluggable registry.** `PipelineScheduleCompiler`
   (`distensor/training/algorithms/pipeline.py`) is an abstract base
   class; concrete schedules register into `_PIPELINE_REGISTRY` and are
   resolved by name via `get_pipeline_compiler`. Adding a schedule does
   not require touching the trainer or the planner.
3. **Currently registered:** `gpipe` (`GPipeCompiler`), `1f1b`
   (`OneFOneBCompiler`), `interleaved` (`InterleavedCompiler`).
   `InterleavedCompiler.compile` raises `NotImplementedError` — it is
   registered to reserve the name and surface a clear error if a user
   selects it before the execution path lands.

## Consequences

### Positive

- 1F1B keeps activation memory bounded by the pipeline depth, not the
  microbatch count — a worker that fits one stage of forward
  activations fits the steady-state schedule regardless of how many
  microbatches the trainer chooses.
- Registry keeps each schedule isolated to its own compiler class.
  Users with abundant memory can opt into `gpipe` per-run; future
  `zero_bubble` lands as a new file plus one `register_pipeline_schedule`
  call.
- Bubble fraction stays observable for capacity planning via
  `distensor.nn.analysis.estimated_bubble_fraction`.

### Negative

- 1F1B does not eliminate the pipeline bubble — the
  `(pp - 1) / (2 * pp - 1)` term in
  `distensor/nn/analysis.py` is intrinsic.
- Memory-rich users pay an opportunity cost: GPipe with enough memory
  amortizes the bubble more aggressively per microbatch, but is not
  the default.
- Selecting `interleaved` today fails fast — discoverable via the
  enum but not yet runnable.

### Neutral

- Stage-to-stage tensor transfer is a separate concern handled by
  `distensor/sync/pp_transfer.py`; the schedule compiler emits ops
  consumed by that path.
- Each schedule is a small file under
  `distensor/training/algorithms/`; the compile-time output is a
  list of pipeline ops, not generated code.

## Alternatives considered

- **GPipe as default.** Rejected: activation memory scales with
  microbatch count, which is exactly the failure mode on consumer
  workers. Available as opt-in.
- **Zero-Bubble as default.** Rejected: not yet integrated. The
  registry pattern leaves the door open without forcing a premature
  commitment.
- **Single hardcoded schedule, no registry.** Rejected: TP/DP/PP are
  all 4D-parallelism axes the user configures; pinning the PP
  schedule alone is inconsistent with the rest of the API.

## References

- Code: `distensor/training/algorithms/pipeline.py`
  (`PipelineScheduleCompiler`, `GPipeCompiler`, `OneFOneBCompiler`,
  `InterleavedCompiler`, `_PIPELINE_REGISTRY`,
  `register_pipeline_schedule`, `get_pipeline_compiler`).
- Code: `distensor/sync/pp_transfer.py` (cross-stage transfer).
- Code: `distensor/core/config.py` (`PipelineSchedule` enum,
  `TrainingConfig.pipeline_schedule`).
- Code: `distensor/nn/analysis.py` (`estimated_bubble_fraction`).
- Reference: Narayanan et al., "Efficient Large-Scale Language Model
  Training on GPU Clusters Using Megatron-LM" (2021).
- Related ADRs: [0001](0001-driver-mediated-execution.md).
