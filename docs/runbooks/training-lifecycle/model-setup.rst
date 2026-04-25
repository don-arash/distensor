Model Setup
===========

Configure your PyTorch model for distributed training with disTensor.

.. seealso::

   Module reference: :doc:`/modules/nn`

Creating a DistributedModel
---------------------------

Wrap your ``nn.Module`` with :class:`~distensor.nn.DistributedModel`. You
must supply a :class:`~distensor.nn.StageMapping`, and (when
``tensor_parallel > 1``) a :class:`~distensor.nn.ShardingSpec`:

.. code-block:: python

   import distensor as ds
   from distensor.nn import DistributedModel, StageMapping, ShardingSpec, Shard

   model = YourModel()

   config = ds.ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

``DistributedModel`` validates the configuration eagerly: the number of
stages must equal ``pipeline_parallel``, every module must be covered by
exactly one stage, and shard dimensions must divide evenly by the TP
degree.

Stage Mapping
-------------

:class:`~distensor.nn.StageMapping` maps a stage index to the list of
module-name patterns owned by that stage. The number of stages must
match ``ParallelConfig.pipeline_parallel``:

.. code-block:: python

   from distensor.nn import StageMapping

   stage_mapping = StageMapping.from_dict({
       0: ["embed", "layers.0", "layers.1"],
       1: ["layers.2", "layers.3", "head"],
   })

``from_dict`` also supports a compact range syntax, ``prefix.start:end``,
which expands to an exclusive range of module names:

.. code-block:: python

   # Equivalent to listing layers.0 ... layers.15 / layers.16 ... layers.31
   stage_mapping = StageMapping.from_dict({
       0: ["embed", "layers.0:16"],
       1: ["layers.16:32", "lm_head"],
   })

For an even split across stages:

.. code-block:: python

   num_layers, num_stages = 12, 2
   per_stage = num_layers // num_stages

   stages: dict[int, list[str]] = {}
   for stage in range(num_stages):
       modules = [f"layers.{stage * per_stage}:{(stage + 1) * per_stage}"]
       if stage == 0:
           modules.insert(0, "embed")
       if stage == num_stages - 1:
           modules.append("lm_head")
       stages[stage] = modules

   stage_mapping = StageMapping.from_dict(stages)

Tensor Parallel Sharding
------------------------

:class:`~distensor.nn.ShardingSpec` maps a glob pattern over parameter
names to a :class:`~distensor.nn.Shard` (with a dimension) or
:class:`~distensor.nn.Replicate`. ``*`` matches any sequence that does
not include a dot:

.. code-block:: python

   from distensor.nn import ShardingSpec, Shard, Replicate

   tp_spec = ShardingSpec.from_dict({
       # Column-parallel (shard output dim)
       "layers.*.attn_q.weight":   Shard(dim=0),
       "layers.*.attn_k.weight":   Shard(dim=0),
       "layers.*.attn_v.weight":   Shard(dim=0),
       "layers.*.mlp_up.weight":   Shard(dim=0),
       # Row-parallel (shard input dim; AllReduce after forward)
       "layers.*.attn_o.weight":   Shard(dim=1),
       "layers.*.mlp_down.weight": Shard(dim=1),
       # Replicated (per-element, small)
       "layers.*.ln.weight":       Replicate(),
   })

**Shard(dim=0)** (column-parallel): output dimension is split across TP
workers; no communication after forward.

**Shard(dim=1)** (row-parallel): input dimension is split; requires an
AllReduce after forward to combine partial outputs.

**Replicate()**: parameter is duplicated across TP workers. Use for
small parameters (layernorm, biases) where sharding overhead exceeds
benefit.

Each dim listed in a ``Shard`` must divide evenly by
``ParallelConfig.tensor_parallel`` — validation fails fast at
``DistributedModel`` construction otherwise.

.. seealso::

   :doc:`sharding-strategies` walks through the Megatron-style attention
   and MLP patterns, the embedding/norm choices, and a complete
   12-layer ``ShardingSpec`` example.

   If construction raises, see
   :doc:`/runbooks/fault-management/debugging-misconfiguration` for the
   error → fix table.

Model Requirements
------------------

For models to work with disTensor:

1. **Standard PyTorch** — any ``nn.Module`` subclass.
2. **Named layers** — modules must be reachable via
   ``model.named_modules()``; patterns in ``StageMapping`` must match
   those names.
3. **Traceable** — the model must be traceable with ``torch.fx``
   (validated at construction, unless the model is on meta device).

Large Model Loading
-------------------

For models too large to materialize in memory, use the
:func:`~distensor.nn.meta` context manager. The model is built on meta
device (no tensor storage); ``DistributedModel`` validates the structure
and defers weight materialization to workers:

.. code-block:: python

   from distensor.nn import DistributedModel, meta

   with meta():
       model = YourLargeModel()

   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

For pretrained weights, :meth:`DistributedModel.from_pretrained` builds
on meta device and attaches a
:class:`~distensor.nn.WeightsSource` that workers use to load their
shard:

.. code-block:: python

   dist_model = DistributedModel.from_pretrained(
       model_id="meta-llama/Llama-2-7b-hf",
       model_class=LlamaForCausalLM,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
       token="hf_...",
   )

See Also
--------

- :doc:`training-loop` — running the trainer
- :doc:`optimizer-config` — optimizer setup
- :doc:`/architecture/training-stack/model-distribution` — sharding internals
