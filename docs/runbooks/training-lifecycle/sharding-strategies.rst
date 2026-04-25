Sharding Strategies
===================

This page applies once you have a transformer (or transformer-shaped
model) and you are writing your first :class:`~distensor.nn.ShardingSpec`
by hand. :doc:`model-setup` covers *how* to plug a spec into
:class:`~distensor.nn.DistributedModel`; this page covers *what* to put
in the spec — the Megatron-style patterns that compose into a numerically
correct, low-traffic TP layout.

Two takeaways before the patterns:

- ``Shard(dim=0)`` is **column-parallel**: split along the **output**
  feature dim. ``Shard(dim=1)`` is **row-parallel**: split along the
  **input** feature dim. The names refer to weight rows/columns of the
  ``[out_features, in_features]`` storage layout.
- The ``f`` and ``g`` operators (ADR-0010, ADR-0011) and the col→row
  fusion (ADR-0012) are inserted by the graph transform automatically.
  You declare *where* tensors are sharded; the transform inserts the
  collectives. Don't put AllReduces in your model code.

Megatron Attention
------------------

Q, K, V are column-parallel; the output projection is row-parallel:

.. code-block:: python

   from distensor.nn import ShardingSpec, Shard, Replicate

   spec = ShardingSpec.from_dict({
       "layers.*.self_attn.q_proj.weight": Shard(dim=0),
       "layers.*.self_attn.k_proj.weight": Shard(dim=0),
       "layers.*.self_attn.v_proj.weight": Shard(dim=0),
       "layers.*.self_attn.o_proj.weight": Shard(dim=1),
   })

Why this composes well:

- Q/K/V column-parallel split the **head** dimension. Each TP rank
  produces the attention outputs for its slice of heads, with no
  cross-rank communication during the attention math itself.
- ``o_proj`` is row-parallel: its input dim matches the column-sharded
  output of attention. Each rank contributes a partial sum; a single
  ``tp_allreduce`` after ``o_proj`` reconstructs the full activation.
- The intermediate activation between Q/K/V and ``o_proj`` is **never
  gathered** — it stays head-sharded across the TP group. That is the
  whole point of the column-parallel → row-parallel pattern: one
  AllReduce at the end of the block instead of one AllGather + one
  AllReduce per matmul.

Megatron MLP
------------

Up-projection column-parallel, activation, down-projection row-parallel:

.. code-block:: python

   spec = ShardingSpec.from_dict({
       "layers.*.mlp.gate_proj.weight": Shard(dim=0),
       "layers.*.mlp.up_proj.weight":   Shard(dim=0),
       "layers.*.mlp.down_proj.weight": Shard(dim=1),
   })

Same shape as attention: split the hidden axis on the way up, run a
pointwise nonlinearity (which preserves feature sharding), then merge
on the way down. The graph transform recognizes this pattern and
**fuses** the col→row pair: it elides the intermediate ``tp_allgather``
that would otherwise materialize the full hidden activation between the
two layers. See ADR-0012 for the full whitelist of pointwise ops the
fusion accepts. You get the optimization for free — no special API
calls.

Embeddings
----------

For now, embeddings are ``Replicate()``:

.. code-block:: python

   spec = ShardingSpec.from_dict({
       "embed_tokens.weight": Replicate(),
       "lm_head.weight":      Shard(dim=0),
   })

Vocab-parallel embeddings (sharding along ``vocab_size``) are out of
scope today. For models with a small-to-medium vocabulary the
replication cost is negligible. The ``g`` operator at column-parallel
inputs (ADR-0011) is what keeps gradients on replicated upstream
parameters numerically identical to single-device training: each rank's
backward through a column-parallel layer produces a partial gradient
w.r.t. its (replicated) input, and ``tp_grad_allreduce`` sums those
partials before they hit ``embed_tokens``.

The ``lm_head`` is column-parallel because its output is the vocab
logits — sharding the vocab axis avoids a final AllReduce on a large
matrix. Loss computation handles the cross-entropy on sharded logits
internally.

LayerNorm / RMSNorm
-------------------

Always ``Replicate()``:

.. code-block:: python

   spec = ShardingSpec.from_dict({
       "layers.*.input_layernorm.weight":          Replicate(),
       "layers.*.post_attention_layernorm.weight": Replicate(),
       "norm.weight":                              Replicate(),
   })

Norm affines are tiny (one vector per layer) and the normalization
itself reduces across the feature axis — sharding the affine parameters
would force an extra AllReduce inside the norm. Replicate them.

Bias Handling
-------------

The transform handles biases automatically based on the matching
weight's shard dim (see ``_shard_module_inplace`` in
``distensor.graph.tp_transform``):

- **Column-parallel** (``Shard(dim=0)``) weight: bias is sharded
  along its single dim alongside the weight. Each rank holds a slice
  of the bias matching its slice of the output features.
- **Row-parallel** (``Shard(dim=1)``) weight: bias is **replicated and
  divided by ``tp_degree``** so the post-AllReduce sum reproduces the
  original bias exactly once. You don't need to declare the bias
  separately for row-parallel layers — the transform handles it.

If you write biases in your spec explicitly, give them the same shard
as their weight: column-parallel biases follow the weight's
``Shard(dim=0)``; row-parallel biases can be ``Replicate()`` (the
transform's ``/tp_degree`` rescaling is keyed off the weight's row
shard, not the bias spec).

Worked Example: 12-Layer Transformer Block
------------------------------------------

A complete spec for a 12-layer LLaMA-style block, hidden=4096,
intermediate=11008, num_heads=32, vocab=32000, with TP=4:

.. code-block:: python

   from distensor.nn import ShardingSpec, Shard, Replicate

   tp_spec = ShardingSpec.from_dict({
       # Attention: Q/K/V column-parallel, o_proj row-parallel
       "layers.*.self_attn.q_proj.weight": Shard(dim=0),
       "layers.*.self_attn.k_proj.weight": Shard(dim=0),
       "layers.*.self_attn.v_proj.weight": Shard(dim=0),
       "layers.*.self_attn.o_proj.weight": Shard(dim=1),

       # MLP: gate/up column-parallel, down row-parallel.
       # The col->row fusion (ADR-0012) elides the intermediate
       # AllGather between up_proj and down_proj automatically.
       "layers.*.mlp.gate_proj.weight": Shard(dim=0),
       "layers.*.mlp.up_proj.weight":   Shard(dim=0),
       "layers.*.mlp.down_proj.weight": Shard(dim=1),

       # Norms: replicate (small, sharding adds a reduce, no benefit)
       "layers.*.input_layernorm.weight":          Replicate(),
       "layers.*.post_attention_layernorm.weight": Replicate(),
       "norm.weight":                              Replicate(),

       # Embedding replicated, lm_head column-parallel on vocab axis.
       "embed_tokens.weight": Replicate(),
       "lm_head.weight":      Shard(dim=0),
   })

Divisibility constraints with TP=4:

- ``q_proj`` / ``k_proj`` / ``v_proj`` are ``[hidden, hidden]`` =
  ``[4096, 4096]``; dim 0 (4096) is divisible by 4. OK.
- ``o_proj`` is ``[hidden, hidden]``; dim 1 (4096) divisible by 4. OK.
- ``gate_proj`` / ``up_proj`` are ``[intermediate, hidden]`` =
  ``[11008, 4096]``; dim 0 (11008) divisible by 4 (= 2752). OK.
- ``down_proj`` is ``[hidden, intermediate]``; dim 1 (11008) divisible
  by 4. OK.
- ``lm_head.weight`` is ``[vocab, hidden]`` = ``[32000, 4096]``; dim 0
  (32000) divisible by 4. OK.

If any of these checks fail at construction time, ``DistributedModel``
raises :class:`~distensor.ConfigurationError` with the offending
parameter name and shape. See :doc:`/runbooks/fault-management/debugging-misconfiguration`
for the full failure → fix table.

Presets
-------

For LLaMA, Mistral, GPT-2, Falcon, and Phi, the presets in
``distensor.nn.sharding.presets`` give you a working spec without typing
the patterns above:

.. code-block:: python

   from distensor.nn.sharding.presets import build_tp_spec

   tp_spec = build_tp_spec("llama")  # or "mistral", "gpt2", "falcon", "phi"

Use a preset as a starting point, then override patterns where your
model's parameter names differ.

See Also
--------

- :doc:`model-setup` — wiring a ``ShardingSpec`` into ``DistributedModel``
- :doc:`/runbooks/advanced/pick-your-parallelism` — choosing TP degree
  vs DP and PP
- :doc:`/runbooks/fault-management/debugging-misconfiguration` — error →
  fix table for sharding mistakes
- :doc:`/architecture/decisions/0010-tp-grad-allreduce-operator` — the
  ``g`` operator
- :doc:`/architecture/decisions/0011-tp-row-parallel-g-operator` — the
  ``f`` operator on the row-parallel side
- :doc:`/architecture/decisions/0012-tp-col-row-fusion` — col→row fusion
