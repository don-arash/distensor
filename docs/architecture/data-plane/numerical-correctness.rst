Numerical Correctness (Repo-Internal Validation)
================================================

This page is for disTensor maintainers. It documents the in-repo
``grad_correctness`` sandbox scenario that validates the distributed
stack against a single-process ``torch`` reference, and how it pairs
with the in-process ``compile_preflight``. Trainers debugging their
own loss curves should read
:doc:`/runbooks/advanced/numerical-correctness` instead.

The scenario is the sandbox's defense against silent numerical bugs
in the collective layer (ring AllReduce accumulation order, DP sync
scaling, TP gather/reduce placement, distributed optimizer updates).

.. seealso::

   - Module reference: :doc:`/modules/training`
   - Sandbox scenarios: :doc:`/runbooks/fault-management/troubleshooting`
   - Compile-time preflight (in-process, no workers needed):
     :mod:`distensor.training.compile_preflight`
   - Trainer-facing parity guide:
     :doc:`/runbooks/advanced/numerical-correctness`

The two correctness layers
--------------------------

disTensor ships two complementary numerical-correctness tools. They
validate different parts of the stack and should be used together:

+-------------------------------+--------------------------------------+--------------------------------------+
| Layer                         | What it validates                    | Where it runs                        |
+===============================+======================================+======================================+
| ``compile_preflight``         | Stage partitioning, FX serde,        | In-process on a scaled-down toy      |
| (driver-side, no workers)     | worker-side forward/backward math,   | model. No Docker, no network.        |
|                               | TP transform correctness.            | Runs in unit tests.                  |
+-------------------------------+--------------------------------------+--------------------------------------+
| ``grad_correctness`` scenario | Ring AllReduce accumulation order,   | Real sandbox: Docker workers,        |
| (distributed, real workers)   | DP sync scaling, TP gather/reduce    | gRPC, P2P, real ``Trainer``.         |
|                               | placement, ``DistributedOptimizer``  |                                      |
|                               | step, distributed checkpoint path.   |                                      |
+-------------------------------+--------------------------------------+--------------------------------------+

If ``compile_preflight`` fails, the partitioning or FX serde is broken
— the distributed stack would be meaningless. Fix that first. If
``grad_correctness`` fails but ``compile_preflight`` passes, the bug is
in the collective/optimizer/checkpoint layer rather than in the graph
compilation.

What the scenario does
----------------------

One seeded training step, two paths, bitwise comparison:

1. **Setup** — ``torch.manual_seed(42)``; build a
   ``sandbox.models.ToyTransformer``; snapshot its initial ``state_dict``.
   Drain ``SyntheticSource`` into a single fixed batch shared by both
   paths.

2. **Reference path** — deep-copy the model, run one
   ``torch.optim.SGD`` step (``lr=1e-2``, no momentum, no weight decay)
   on the full batch in-process. Snapshot post-step ``state_dict``.

3. **Distributed path** — build a ``DistributedModel`` around the
   seeded source model, a ``DistributedOptimizer`` wrapping a torch
   SGD with identical hyperparameters, a single-batch ``DataLoader``,
   and a ``Trainer`` pointed at the sandbox hub. Run one epoch (one step).

4. **Gather** — call ``trainer.save_checkpoint(path)``. This now routes
   through ``DistributedCheckpointer.save_distributed``, which invokes
   ``SaveCheckpointShard`` on **every** worker via gRPC. Each worker
   writes its post-step shard to the shared ``/checkpoints`` volume;
   the coordinator writes a manifest tagging every file with
   ``(pp_stage, dp_rank, tp_rank)`` from the topology.

5. **Reconstruct** —
   :func:`sandbox.state_gather.reconstruct_state_dict` walks the
   manifest, loads each shard, and merges them per the sharding spec:

   - **TP-sharded params** (``Shard(dim=d)``): concat the ``tp_degree``
     slices along ``d``.
   - **Replicated params** (``Replicate()``): assert every TP rank
     holds the same tensor, pick rank 0.
   - **DP replicas**: assert every ``dp_rank > 0`` produces the
     same reconstructed tensor as ``dp_rank == 0``. A divergence
     here means DP AllReduce is broken.
   - **PP stages**: union by source parameter name after un-sanitizing
     FX-serde's ``.`` ↔ ``__`` transformation.

6. **Compare** — ``torch.allclose`` at dtype-aware tolerance (defaults
   to ``atol=rtol=1e-4`` for fp32). Fail-fast on mismatch with the first
   ten divergent parameter names and their ``max|Δ|``.

Running it
----------

.. code-block:: bash

   make sandbox-up
   make sandbox-scenario SCENARIO=grad_correctness

The default ``run()`` entry point sweeps every supported optimizer
(SGD, Adam, AdamW) at DP=2 TP=1 PP=1 against the minimal two-worker
sandbox. Each optimizer gets a fresh ``Trainer`` and a fresh seeded
model so state from earlier sweeps cannot leak forward, and the
scenario fails fast on the first optimizer that diverges. For the
full DP × PP × TP matrix or a single optimizer, call ``run_config``
directly with a richer ``GradCorrectnessConfig``:

.. code-block:: python

   from distensor.core.config import ParallelConfig
   from sandbox.scenarios.grad_correctness import (
       GradCorrectnessConfig,
       run_config,
   )

   run_config(
       hub_endpoint="coordinator:50051",
       checkpoint_dir="/checkpoints",
       config=GradCorrectnessConfig(
           parallel=ParallelConfig(
               data_parallel=2,
               tensor_parallel=2,
               pipeline_parallel=2,
           ),
           optimizer_kind="adam",     # or "sgd", "adamw"
           atol=1e-4,
           rtol=1e-4,
       ),
   )

Supported optimizers and hyperparameter parity
----------------------------------------------

The current sweep covers:

- ``"sgd"`` — ``torch.optim.SGD(lr=1e-2, momentum=0, weight_decay=0)``
- ``"adam"`` — ``torch.optim.Adam(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)``
- ``"adamw"`` — ``torch.optim.AdamW(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)``

Hyperparameters are pinned to module-level constants
(``_LEARNING_RATE``, ``_ADAM_BETAS``, ``_ADAM_EPS``) so the reference
path (a plain ``torch.optim`` instance on the driver) and the
distributed path (a ``DistributedOptimizer`` wrapping the same
``torch.optim`` class, shipped to every worker via
``OptimizerSpec``) stay in lockstep. Adding a new optimizer means
(1) adding a branch to both ``_make_reference_optimizer`` and
``_make_distributed_base_optimizer``, (2) making sure the distensor
trainer ships a matching ``OptimizerSpec`` to workers for that kind,
and (3) extending ``_SUPPORTED_OPTIMIZERS`` so the default sweep
picks it up.

Scope boundaries (by design)
----------------------------

- **One step only.** Per-step floating-point drift compounds over
  training; a multi-step comparison cannot distinguish drift from a
  real bug. The scenario bounds the error surface to exactly one
  forward + one backward + one collective round + one optimizer step.

- **Weights-only comparison.** The scenario compares post-step model
  parameters against a single-process ``torch`` reference. It does
  not (yet) reconstruct and compare the distributed optimizer state
  — that becomes interesting when ZeRO-1/2/3 ship, since each of
  those shards optimizer state across ranks and a correct post-step
  weights comparison is already sufficient to catch their math bugs.

- **``ToyTransformer`` model only.** The scenario uses a small model
  so it runs in seconds. The validation is of the *stack*, not of a
  specific production model — if the distributed stack reproduces
  single-process math for ToyTransformer, the same guarantees hold
  for any FX-traceable model.

- **Dtype-aware tolerances**. The scenario resolves ``atol``/``rtol``
  from the configured ``dtype`` via ``_DTYPE_TOLERANCES``:
  fp64 = 1e-7, fp32 = 1e-4, fp16 = 1e-3, bf16 = 5e-2. Explicit
  ``atol``/``rtol`` in ``GradCorrectnessConfig`` still override the
  default when you need to tighten or loosen for a specific run.

Dtype sweep and platform gating
-------------------------------

The default ``run()`` sweeps every ``(optimizer, dtype)`` cross
product in ``_SUPPORTED_OPTIMIZERS × _SUPPORTED_DTYPES``
(currently ``{sgd, adam, adamw} × {float32, bfloat16}`` = 6 sweeps).
Each sweep casts ``ToyTransformer`` to the target dtype **before**
compile so the FX serde round trip is actually exercised at that
precision — this is made possible by the dtype preservation in
:mod:`distensor.nn.module_registry`, where every extractor records
``"dtype": _param_dtype(m)`` and every builder calls ``_apply_dtype``
post-construction.

Non-fp32 dtypes are gated behind a subprocess probe. Some Linux/ARM64
PyTorch wheels (notably the one used in the Docker sandbox on Apple
Silicon hosts) ``SIGILL`` inside ``nn.Linear``'s bf16 CPU kernel.
``SIGILL`` can't be caught with ``try``/``except``, so ``run()``
spawns a throwaway subprocess that constructs a tiny Linear at the
target dtype and runs one forward. If the subprocess exits non-zero,
the scenario logs a warning and skips every sweep for that dtype
while still running the fp32 sweeps. On a supported host, all six
sweeps run end-to-end.

The dtype round trip is additionally covered by
``tests/nn/test_module_registry_dtype.py`` — unit tests that
construct each stateful layer type (Linear, Embedding, LayerNorm,
BatchNorm*, GroupNorm, RMSNorm, Conv*) at fp32/fp64/bf16, round-trip
through ``extract_layer_spec`` + ``reconstruct_layer``, and assert
the rebuilt module preserves the parameter dtype. bf16 cases skip
when the host PyTorch build cannot execute bf16 Linear.

Interpreting failures
---------------------

When the scenario fails, it raises ``AssertionError`` with the first
ten divergent parameters and their ``max|Δ|``. Triage in this order:

1. **Did the distributed checkpoint actually happen?**
   Look for the manifest at
   ``{checkpoint_dir}/grad_correctness/gather_*/manifest.json``.
   If it is missing or has zero ``shard_files``, ``trainer.save_checkpoint``
   fell back to the legacy ``save_local`` path — check that
   ``self._client_managers`` and ``self._topology`` are populated by
   the time ``save_checkpoint`` runs.

2. **Did every worker write its shard?**
   The manifest should have one ``ShardFileInfo`` per topology position.
   Each ``filename`` should resolve to a file on the shared
   ``/checkpoints`` volume. A missing file usually means the volume is
   not mounted identically across containers.

3. **Are the TP slices merging correctly?**
   If the first divergent params are TP-sharded (check your
   ``ShardingSpec``), the likely cause is a mismatch between the
   sharding spec and the actual worker state — for instance, concat
   along the wrong dim, or a parameter that the spec thinks is
   replicated but is actually sharded.

4. **Are DP replicas identical?**
   If ``reconstruct_state_dict`` raises
   ``"DP replicas disagree on …"``, DP AllReduce is not producing
   bit-identical replicas across ``dp_rank > 0``. This is a
   ``DistributedOptimizer`` / DP-sync layer bug, not a compile bug.

5. **Did both paths see the same initial weights?**
   ``_draw_fixed_batch`` and the seeded ``torch.manual_seed(_SEED)``
   should guarantee parity, but a drift in the model constructor
   (new ``nn.Module`` subclasses that consume RNG non-deterministically)
   would surface as a divergence on every parameter.

The distributed checkpoint path
-------------------------------

Before this scenario, ``Trainer.save_checkpoint`` always routed through
``DistributedCheckpointer.save_local``, which snapshots the driver's
local copy of the model. In a real distributed run the driver's copy
holds **initial** weights — it never receives the per-step updates that
happen on the workers — so the checkpoint was recording nothing real.

``Trainer.save_checkpoint`` now checks ``self._client_managers`` and
``self._topology``. When both are populated (i.e. the trainer is
attached to live workers), it routes through
``DistributedCheckpointer.save_distributed``, which:

- calls ``SaveCheckpointShard`` on every worker in the topology,
- writes each worker's shard to
  ``{checkpoint_dir}/dp{dp}_tp{tp}_pp{pp}/`` so the file layout
  encodes the coordinate even if the manifest is lost,
- tags every ``ShardFileInfo`` with the writing worker's
  ``(pp_stage, dp_rank, tp_rank)`` from ``TopologyAssignment``,
- populates ``ModelCheckpointInfo`` with the real parallel degrees.

The ``save_local`` path remains as the fallback for non-distributed
mode (single process, no hub).
