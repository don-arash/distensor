Pick Your Parallelism
=====================

A decision aid for trainers tuning DP / TP / PP / ZeRO-3 by hand,
instead of relying on :func:`distensor.plan_and_allocate`.

The planner is the right default. Reach for this page when you have
opinions about the layout — a specific topology, an unusual model, or
a profiler run telling you the planner's pick is leaving throughput on
the floor.

Decision Matrix
---------------

.. list-table::
   :header-rows: 1
   :widths: 12 28 28 32

   * - Axis
     - Helps when
     - Hurts when
     - Hardware prerequisites
   * - **DP**
     - You have memory headroom and want more throughput. Scales
       linearly until AllReduce dominates step time.
     - Memory is tight (DP replicates the full model + optimizer
       state per rank). Without ZeRO, every replica pays the full
       optimizer cost.
     - Any interconnect. AllReduce is at ``optimizer.step()`` —
       latency-tolerant. Cross-node Ethernet is fine for moderate DP.
   * - **TP**
     - A single layer doesn't fit in one GPU's memory (large hidden
       size, large vocab projection). Reduces per-rank activation
       memory in proportion to ``tensor_parallel``.
     - Communication is on the **critical path** of every forward and
       backward pass. Without fast intra-node interconnect, TP is a
       throughput regression.
     - **NVLink or InfiniBand** within the TP group. See CLAUDE.md
       Production Notes item 3 — TP across slow links is a
       misconfiguration, not a tradeoff.
   * - **PP**
     - The whole model doesn't fit on a node's worth of GPUs even
       with TP. Splits parameters and activations across stages.
     - Pipeline bubble eats throughput at low ``num_micro_batches``.
       Cross-stage transfer is a serial dependency.
     - Any interconnect that handles the activation tensor between
       adjacent stages. Same node or cross-node both work.
   * - **ZeRO-3**
     - DP replicas are running out of memory on optimizer state +
       gradients + parameters. ZeRO-3 shards all three across the
       DP group.
     - You're already bandwidth-bound on AllReduce. ZeRO-3 trades
       comm volume for memory: more collectives during forward and
       backward, not just at step.
     - Same as DP — but you need enough bandwidth that the extra
       gathers/scatters during forward don't dominate.

Composition Rules
-----------------

Three rules that keep the topology sane:

1. **TP within a node.** TP traffic is on the critical path of every
   matmul; put the TP group on NVLink/InfiniBand. A single 8-GPU node
   is the canonical TP=8 unit.
2. **PP across nodes.** PP transfer happens once per stage boundary
   per micro-batch — much lower volume than TP. Put PP-adjacent stages
   on different nodes; this is also where you naturally find more
   total memory.
3. **DP outermost.** DP AllReduces happen at ``optimizer.step()``;
   they're the most latency-tolerant collective in the system. Put DP
   replicas on whatever's left, including across regions if you have
   to.

In code, these rules are encoded by ``ParallelConfig``: workers are
assigned to ``(dp_rank, tp_rank, pp_stage)`` positions and the Hub
allocates with intra-group co-location preference for TP first, then
PP, then DP.

Pipeline Bubble
---------------

Pipeline parallelism introduces a bubble — the cost of filling and
draining the pipeline. With ``pipeline_parallel = P`` stages and
``num_micro_batches = M``, the GPipe bubble fraction is
``(P - 1) / (P + M - 1)``: large when ``M`` is small, small when
``M`` is large. **1F1B** (the production default; see
:class:`distensor.PipelineSchedule`) reduces peak activation memory
and overlaps better, but does not eliminate the bubble — it has the
same start-up and tear-down cost as GPipe.

Rule of thumb: ``num_micro_batches >= 4 * pipeline_parallel`` keeps
the bubble fraction below ~20%. See
:doc:`/runbooks/advanced/performance-tuning` for the full schedule
table.

DP and ZeRO-3
-------------

DP scales throughput linearly until the AllReduce at
``optimizer.step()`` saturates the interconnect. Tune
``bucket_size_mb`` and pick a topology-appropriate ``allreduce_op``
(``ring`` for ring topologies, ``tree`` for fat-tree, etc.) before
giving up on DP scaling.

ZeRO-3 (set ``optimizer_strategy="zero3"`` on
:class:`~distensor.ParallelConfig`) shards parameters, gradients, and
optimizer state across the DP group. Memory drops by roughly
``data_parallel`` ×; communication volume rises because parameters
must be all-gathered before each forward/backward, not just reduced
at step. Reach for ZeRO-3 when DP replicas are out of memory; stay on
plain DP when they're not.

Worked Example: 8 H100s, 1B Params
----------------------------------

Single 8x H100 80GB node. Model: 1B params, bf16, Adam optimizer.

**Memory budget (per rank, no parallelism, fp32 master weights and
Adam moments):**

- Parameters (bf16): 1B × 2B = 2 GB
- Gradients (bf16): 2 GB
- Adam optimizer state (fp32 master + 2 moments): 1B × 12B = 12 GB
- Activations (depends on batch × seq × hidden × layers; for a 1B
  model at typical settings, on the order of 10–30 GB)

That's ~16 GB of static state. Comfortably fits in 80 GB. With room
for batch and activation memory, **all eight GPUs as DP replicas** is
the right call:

.. code-block:: python

   from distensor import ParallelConfig

   config = ParallelConfig(
       data_parallel=8,
       tensor_parallel=1,
       pipeline_parallel=1,
       allreduce_op="ring",
       optimizer_strategy="dp",
   )
   # total_workers = 8 × 1 × 1 = 8

Why not TP? At 1B params the model fits per-rank; introducing TP adds
critical-path AllReduces with no memory benefit you actually need.

Why not PP? Same reason — PP solves a memory problem you don't have,
and adds bubble cost.

Why not ZeRO-3? Plain DP × 8 × 16 GB = 128 GB of replicated state,
but each rank only has to fit 16 GB. ZeRO-3's comm overhead is not
worth it here.

If the model were 13B (≈ 200 GB of state) on the same hardware, the
answer flips: TP=8 to fit the per-layer state on the node, DP=1,
PP=1. If it were 70B, you'd want a multi-node config with TP within
each node and PP across nodes — at which point you should let
:func:`distensor.plan_and_allocate` do the arithmetic.

When to Defer to the Planner
----------------------------

If you don't have a strong opinion about the layout, hand the planner
a :class:`~distensor.ModelSpecs` and let it pick:

.. code-block:: python

   import distensor as ds

   model_specs = ds.ModelSpecs(
       num_params=1_000_000_000,
       dtype="bf16",
       optimizer_strategy="zero3",
       hidden_size=4096,
       num_layers=32,
       sequence_length=2048,
   )
   alloc = ds.plan_and_allocate(
       run_id="my-run",
       model_specs=model_specs,
       target_global_batch=128,
   )

The planner uses the live mesh, the model's memory profile, and the
target batch to pick a feasible config. Override only when you've
profiled and have a concrete reason.

See Also
--------

- :doc:`/runbooks/advanced/performance-tuning` — tuning knobs once the
  axes are picked
- :doc:`/runbooks/job-management/worker-allocation` —
  ``plan_and_allocate`` and manual allocation
- :doc:`/runbooks/training-lifecycle/sharding-strategies` — what to put
  in the TP spec once you've picked a TP degree
- :doc:`/runbooks/fault-management/debugging-misconfiguration` —
  catching layout mistakes at construction time
