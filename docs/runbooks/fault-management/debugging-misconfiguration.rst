Debugging Misconfiguration
==========================

Mapping common :class:`~distensor.ConfigurationError` messages from
:class:`~distensor.nn.DistributedModel` and
:class:`~distensor.ParallelConfig` to causes and fixes. Each entry
shows the actual exception text (or a near-verbatim paraphrase),
the underlying cause, and where to read more.

DistributedModel construction validates configuration eagerly, so
these failures land at the line you wrap your model — not 20 minutes
into a run.

Stage Count vs ``pipeline_parallel``
------------------------------------

.. code-block:: text

   ConfigurationError: Stage count (3) doesn't match pipeline_parallel (2)

**Cause.** ``StageMapping`` has ``N`` stages but
``ParallelConfig.pipeline_parallel`` is set to a different number.
``DistributedModel._validate`` enforces equality.

**Fix.** Either add/remove stages in the mapping, or change
``pipeline_parallel`` to match. They must always agree.

.. code-block:: python

   # If you have 3 stages, set pipeline_parallel=3.
   config = ds.ParallelConfig(pipeline_parallel=3)

→ See :doc:`/runbooks/training-lifecycle/model-setup` for stage layout.

Missing ``tensor_parallel_spec`` When TP > 1
--------------------------------------------

.. code-block:: text

   ConfigurationError: tensor_parallel > 1 but no tensor_parallel_spec provided

**Cause.** ``ParallelConfig.tensor_parallel`` is greater than 1, but
``DistributedModel`` was constructed without a
:class:`~distensor.nn.ShardingSpec`.

**Fix.** Build a ``ShardingSpec`` and pass it as
``tensor_parallel_spec=...``. See
:doc:`/runbooks/training-lifecycle/sharding-strategies` for the
patterns. For supported architectures, the fastest path is a preset:

.. code-block:: python

   from distensor.nn.sharding.presets import build_tp_spec
   tp_spec = build_tp_spec("llama")

Stage Mapping Doesn't Cover Every Module
----------------------------------------

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Modules not assigned to any stage: ['lm_head']

or

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Modules in mapping not found in model: ['embed_tokens']

**Cause.** ``StageMapping.validate_against_modules`` requires every
top-level callable module from the model to appear in **exactly one**
stage. Either a module is missing from the mapping or the mapping
references a name that doesn't exist on the model.

**Fix.** Compare the mapping against
``[name for name, _ in model.named_modules()]``. The mapping must be
exhaustive. Watch out for:

- Renames (``embed`` vs ``embed_tokens``, ``head`` vs ``lm_head``).
- Top-level modules added late and forgotten (final ``norm``,
  ``lm_head``, dropout layers).
- Range syntax that's off-by-one. ``layers.0:8`` means
  ``layers.0 ... layers.7`` — exclusive end.

.. code-block:: python

   stage_mapping = StageMapping.from_dict({
       0: ["embed_tokens", "layers.0:16"],
       1: ["layers.16:32", "norm", "lm_head"],   # don't forget norm
   })

Module Assigned to Multiple Stages
----------------------------------

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Module 'layers.5' assigned to multiple stages: 0 and 1

**Cause.** Same module name appears in more than one stage's list.
Easy mistake when ranges overlap (``layers.0:6`` then ``layers.5:10``).

**Fix.** Make ranges disjoint. ``StageMapping.from_dict``'s range
syntax is ``start:end`` exclusive end — ``layers.0:6`` covers
``0..5``, the next stage should start at ``6``.

Non-contiguous Stage IDs
------------------------

.. code-block:: text

   ConfigurationError: Stage IDs must be contiguous from 0:
       got [0, 2, 3], expected [0, 1, 2]

**Cause.** Stage keys must be ``0, 1, ..., N-1`` with no gaps.
``StageMapping.__post_init__`` enforces this.

**Fix.** Renumber stages. Stages are an ordered pipeline, not labels.

.. code-block:: python

   # Wrong:
   StageMapping.from_dict({0: [...], 2: [...], 3: [...]})
   # Right:
   StageMapping.from_dict({0: [...], 1: [...], 2: [...]})

Empty Stage
-----------

.. code-block:: text

   ConfigurationError: Stage 1 has no modules assigned

**Cause.** A stage's module list is empty. Pipeline stages must do
work; the validator rejects a stage with nothing in it.

**Fix.** Either remove the empty stage (and renumber so IDs stay
contiguous) or move modules into it.

Shard Dim Doesn't Divide Evenly by TP Degree
--------------------------------------------

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Dimension 0 of 'layers.0.self_attn.q_proj.weight' (size 4097)
       not divisible by TP degree 4

**Cause.** ``ShardingSpec.validate_against_params`` checks every
sharded weight: the dimension being split must be divisible by
``tensor_parallel``. Off-by-one hidden sizes (e.g., 4097 instead of
4096) and unfortunate vocabularies (e.g., 32001 with TP=4) trigger
this most often.

**Fix.** Either change the model's dimension to a multiple of
``tensor_parallel``, or change ``tensor_parallel`` to a divisor of the
dimension. There's no padding fallback — divisibility is a
prerequisite.

→ See :doc:`/runbooks/training-lifecycle/sharding-strategies` for the
divisibility checklist on a 12-layer block.

Shard Dim Out of Range
----------------------

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Shard dim=2 invalid for 'layers.0.input_layernorm.weight'
       with shape (4096,)

**Cause.** A ``Shard(dim=N)`` references a dimension the parameter
doesn't have. LayerNorm/RMSNorm weights are 1-D, so only ``dim=0`` is
valid — and even then, you almost always want ``Replicate()`` for
norms. Linear weights are 2-D (``dim=0`` or ``dim=1``).

**Fix.** Use ``Replicate()`` for norm affines. For Linear weights,
remember the convention: ``Shard(dim=0)`` is column-parallel (output
dim, e.g., Q/K/V), ``Shard(dim=1)`` is row-parallel (input dim, e.g.,
o_proj).

Pattern Matches Nothing
-----------------------

.. code-block:: text

   ConfigurationError: Invalid sharding configuration:
       Pattern 'layers.*.attention.q_proj.weight' matches no parameters

**Cause.** A glob pattern in ``ShardingSpec`` doesn't match any actual
parameter name. Common reasons: the model uses ``self_attn`` instead
of ``attention``, or the wrong wildcard depth (``*`` matches a single
component without dots).

**Fix.** Print the model's parameter names and tighten the patterns:

.. code-block:: python

   for name, _ in model.named_parameters():
       print(name)

Importing the Wrong ``StageMapping``
------------------------------------

.. code-block:: text

   AttributeError: 'StageMapping' object has no attribute 'from_dict'

(or a type mismatch deep inside ``DistributedModel`` validation that
points at the wrong class.)

**Cause.** There are **two** ``StageMapping`` classes in disTensor:

- :class:`distensor.nn.StageMapping` — the **trainer-facing**
  configuration class. Has ``from_dict``, ``from_ranges``,
  ``from_module_list``. This is what you want.
- ``distensor.graph.types.StageMapping`` — an **internal**
  representation used by the graph analyzer to carry per-stage
  FLOPs/memory profiles. It is *not* a substitute for the
  user-facing class.

The top-level ``distensor.StageMapping`` re-exports the
``distensor.graph.types`` one (intended for advanced graph work),
which is why blindly doing ``from distensor import StageMapping``
sometimes lands on the wrong class.

**Fix.** Always import from ``distensor.nn``:

.. code-block:: python

   from distensor.nn import StageMapping  # trainer-facing, has from_dict

→ See :doc:`/runbooks/training-lifecycle/model-setup` for the
canonical usage.

``ParallelConfig`` Total Workers vs Mesh Size
---------------------------------------------

There is no automatic check inside ``DistributedModel`` that
``ParallelConfig.total_workers`` (= ``data_parallel * tensor_parallel
* pipeline_parallel``) matches the mesh you'll actually allocate
against. The mismatch shows up at allocation time:

.. code-block:: text

   MeshError: requested worker_count=16 but ParallelConfig requires 32

**Cause.** ``ParallelConfig.total_workers`` and the
``AllocationConstraints.worker_count`` (or the mesh you're requesting
against) disagree.

**Fix.** Compute and use ``config.total_workers``:

.. code-block:: python

   config = ds.ParallelConfig(data_parallel=4, tensor_parallel=2, pipeline_parallel=2)
   alloc = ds.request_allocation(
       run_id="my-run",
       constraints=ds.AllocationConstraints(worker_count=config.total_workers),
   )

→ See :doc:`/runbooks/job-management/worker-allocation` for the full
allocation flow.

``sequence_parallel > 1``
-------------------------

.. code-block:: text

   ConfigurationError: sequence_parallel=2 is not yet implemented end-to-end.
       The config accepts the field for forward-compatibility, but
       WorkerTopology, the sync layer, and kernels do not yet partition
       activations along the sequence dimension. Use sequence_parallel=1
       until SP support lands.

**Cause.** SP is reserved on the config surface but not implemented
end-to-end. ``ParallelConfig.__post_init__`` rejects it loudly to
prevent silently-misconfigured runs.

**Fix.** Set ``sequence_parallel=1``. There is no workaround.

Model Not FX-Traceable
----------------------

.. code-block:: text

   TraceabilityError: Model contains data-dependent control flow ...

**Cause.** :func:`distensor.trace_model` runs ``torch.fx.symbolic_trace``
to validate model structure during ``DistributedModel`` construction.
Models with data-dependent ``if``/``while``, dynamic shapes from
Python integers, or non-traceable third-party ops fail this step.

**Fix.** Common rewrites:

- Replace ``if x.sum() > 0`` with a ``torch.where``.
- Mark non-traceable submodules as leaf modules with
  ``fx.wrap`` / ``@fx.wrap``.
- Avoid Python-level shape arithmetic that depends on tensor values.

If the model is on meta device, FX still traces structure (no real
forward runs) — failures here are real and need fixing.

See Also
--------

- :doc:`/runbooks/training-lifecycle/model-setup` — the canonical setup
  this page debugs.
- :doc:`/runbooks/training-lifecycle/sharding-strategies` — patterns
  that avoid most TP errors above.
- :doc:`/runbooks/advanced/pick-your-parallelism` — picking the axes
  before you write the spec.
- :doc:`troubleshooting` — connection, worker, and runtime errors that
  aren't config-time.
- :doc:`recovery` — what to do when training fails after start.
