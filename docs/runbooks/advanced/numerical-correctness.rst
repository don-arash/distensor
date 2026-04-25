Numerical Correctness
=====================

**Symptom:** *"My distributed loss curve diverges from my single-process
baseline."* The distributed run trains, workers register, no errors are
raised — but the loss does not match (or does not even closely track)
what the same model produces on a single GPU. This page is the trainer's
checklist for narrowing that down.

.. note::

   This is a trainer-facing guide. The repo-internal validation scenario
   that maintainers run against the in-repo Docker sandbox is documented
   at :doc:`/architecture/data-plane/numerical-correctness`. **Do not
   run** ``make sandbox-scenario SCENARIO=grad_correctness`` against
   your own training job — it is a sandbox harness, not a tool that
   inspects external clusters.

First stop: ``compile_preflight``
---------------------------------

Before suspecting the collective layer, rule out a graph-compilation
bug. :func:`distensor.training.compile_preflight.validate_compilation`
runs your model through the full producer contract (FX trace, stage
compile, serde, chained PP forward, backward at ``tp=dp=1``) **in
process** on a scaled-down copy and asserts numerical parity against
the source model. No workers, no Docker, no network — and it raises
:class:`distensor.core.exceptions.ConfigurationError` with the first
diverging parameter on any mismatch.

.. code-block:: python

   from distensor.training.compile_preflight import validate_compilation
   from distensor.nn.sharding.stage_mapping import StageMapping

   # A toy version of your production model: same module names, same
   # forward signature, smaller dims so it fits on one device.
   toy = build_my_model(hidden=128, layers=2)
   stage_mapping = StageMapping.from_model(toy, pp_degree=1)
   sample = torch.randn(2, 128)

   report = validate_compilation(toy, stage_mapping, sample)
   print(report.forward_max_abs_diff, report.grad_max_abs_diff)

If ``validate_compilation`` raises, the bug is in stage partitioning,
FX serde, or the worker-side forward/backward — fix that before
spending time on collective debugging. If it passes and your
distributed run still diverges, the bug lives in the collective layer
or in your training loop (data ordering, optimizer config, dropout
seed, etc.).

Second stop: a tiny single-process baseline
-------------------------------------------

The most reliable way to localize numerical drift is to run the same
model, the same data, and the same optimizer in **two** configurations
and compare loss curves over the first ~100 steps:

1. Single process, ``ds.init(mode="local")``, batch size small enough
   to fit on one device.
2. Your distributed configuration with the same global batch size
   (i.e. ``per_device_batch * dp_degree == single_process_batch``).

Seed determinism end to end before the loop:

.. code-block:: python

   from distensor.testing import set_deterministic

   set_deterministic(seed=42)   # seeds python/torch/numpy + cudnn deterministic

Capture loss values from both runs and compare:

.. code-block:: python

   import numpy as np
   import numpy.testing as npt

   single = np.array([...])  # 100 loss values from local run
   dist   = np.array([...])  # 100 loss values from distributed run

   # fp32 default; loosen for bf16/fp16 mixed precision.
   npt.assert_allclose(dist, single, atol=1e-4, rtol=1e-4)

If the curves match for the first step but diverge over time, the
collective math is correct and you are looking at compounding
floating-point drift — expected, and bounded by dtype. If they diverge
on **step 1**, the bug is in initialization, data sharding, or the
first forward/backward, and you have a directly reproducible case.

What to vary to localize the bug
--------------------------------

Once you have the two-curve setup, hold everything fixed and vary one
axis at a time:

- ``dp_degree`` only (``tp=pp=1``) — isolates DP sync.
- ``tp_degree`` only (``dp=pp=1``) — isolates TP gather/reduce.
- ``pp_degree`` only (``dp=tp=1``) — isolates pipeline scheduling.
- Optimizer kind (SGD without momentum is the strictest baseline).
- Dtype (fp32 first; bf16/fp16 only after fp32 matches).

The first axis that introduces divergence points at the subsystem to
investigate.

Tolerances for your own parity tests
------------------------------------

If you write parity assertions in your own test suite, reuse the
dtype-aware tolerance table in :mod:`distensor.testing.numerical`
rather than hand-picking ``atol``/``rtol``:

.. code-block:: python

   import torch
   from distensor.testing import TOLERANCES, assert_parity

   atol, rtol = TOLERANCES[torch.float32]   # (1e-4, 1e-4)
   # Or let assert_parity infer from the reference tensor's dtype:
   assert_parity(actual, reference, name="step_0_loss")

The current values are:

+--------------+---------+---------+
| dtype        | atol    | rtol    |
+==============+=========+=========+
| float64      | 1e-7    | 1e-7    |
+--------------+---------+---------+
| float32      | 1e-4    | 1e-4    |
+--------------+---------+---------+
| float16      | 1e-3    | 1e-3    |
+--------------+---------+---------+
| bfloat16     | 5e-2    | 5e-2    |
+--------------+---------+---------+

These are calibrated to absorb ring-AllReduce reduction-order noise
(~1e-9 per element) and Adam's ``div``/``sqrt`` rounding (~1e-7) at
fp32, with headroom; bf16's three mantissa decimals force a much
looser floor.

Reference parity-test pattern
-----------------------------

The repo's own parity tests live under ``tests/numerical/``. They are
not something you run against your training job, but they are good
templates for writing your own:

- ``tests/numerical/test_dp_parity.py`` — DP AllReduce sync against a
  single-process reference. Shape to copy when you want to validate
  that DP gradient averaging matches the math you expect.
- ``tests/numerical/test_tp_replicate_grad.py`` — TP gradient parity
  for parameters that are ``Replicate()`` across the TP group. The
  most common place for a TP bug to hide.
- ``tests/numerical/test_tp_row_parallel_grad.py`` — TP row-parallel
  gradient parity. Useful when your model has a row-parallel linear
  (e.g. a TP-sharded ``mlp_down``).

The harness those tests share —
:func:`distensor.testing.set_deterministic`,
:class:`distensor.testing.GoldenModels`,
:func:`distensor.testing.assert_parity`,
:func:`distensor.testing.golden_input` — is part of the public
``distensor.testing`` surface and safe to import from your own tests.

What **not** to do
------------------

- **Do not** run ``make sandbox-scenario SCENARIO=grad_correctness``
  against your training job. That target boots the in-repo Docker
  sandbox and is meaningful only for disTensor maintainers validating
  changes to the collective/optimizer/checkpoint layer. It does not
  inspect, attach to, or compare against an external cluster.
- **Do not** compare loss curves across different per-device batch
  sizes without rescaling the global batch. Different global batches
  see different gradients; they should not match step-for-step.
- **Do not** use ``atol=0`` for fp32 distributed runs. Ring-AllReduce
  reduction order produces ~1e-9 per-element noise that is genuinely
  bit-for-bit nondeterministic across world sizes; insisting on
  bitwise equality will fail on correct math.

When to escalate
----------------

If ``compile_preflight`` passes, the single-process baseline matches
yours at ``dp=tp=pp=1``, and the distributed run still diverges on
step 1 at ``dp>1`` or ``tp>1``, you may be hitting a real bug in the
collective layer. File an issue with:

- The minimal model and config that reproduces.
- ``compile_preflight`` report (it serializes cleanly).
- Loss values from both runs for the first 5 steps.
- Your dtype, parallel degrees, and optimizer kind.

.. seealso::

   - :func:`distensor.training.compile_preflight.validate_compilation`
     — first-stop driver-side preflight.
   - :mod:`distensor.testing.numerical` — public parity helpers and
     tolerance table.
   - :doc:`/architecture/data-plane/numerical-correctness` —
     repo-internal validation scenario (maintainers only).
