Profiling
=========

Profile and analyze training performance using the ``distensor.profiling``
module.

.. seealso::

   Module reference: :doc:`/modules/profiling`

Quick Profiling
---------------

``profile_training`` runs a short pass on the actual model, measures timing and
memory, analyses bottlenecks, and produces recommendations. It takes a
``DistributedModel`` (not a ``Trainer``):

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(
       model=dist_model,
       parallel_config=config,   # optional; defaults to model's config
       data_loader=loader,       # optional; synthetic data if None
       num_steps=10,
       warmup_steps=2,
       gpu_memory_capacity_gb=80.0,
   )
   print(result.summary())

ProfileResult
-------------

``ProfileResult`` is the dataclass returned by ``profile_training``. All fields
are populated directly from measured timings and ``StepTiming`` samples.

.. code-block:: python

   # Overall metrics
   print(f"Throughput:    {result.actual_throughput:.1f} samples/sec")
   print(f"Avg step time: {result.actual_time_per_step_ms:.1f} ms")
   print(f"Steps:         {result.num_steps}")

   # Bottleneck (one of: "compute", "memory", "network", "pipeline", ...)
   print(f"Bottleneck: {result.bottleneck}")
   print(f"Details:    {result.bottleneck_details}")

   # Overhead
   print(f"Communication: {result.communication_overhead:.1%}")
   print(f"Pipeline bubble: {result.pipeline_bubble:.1%}")

   # Memory per worker (GB)
   for worker_id, mem_gb in sorted(result.actual_memory_per_worker.items()):
       print(f"{worker_id}: {mem_gb:.2f} GB")

   # Per-stage utilization
   for stage_id, util in sorted(result.stage_utilization.items()):
       print(f"Stage {stage_id}: {util:.1%}")

Per-Step Timing
---------------

Each entry in ``result.step_timings`` is a ``StepTiming``:

.. code-block:: python

   for t in result.step_timings:
       print(
           f"step={t.step} "
           f"total={t.total_ms:.1f}ms "
           f"fwd={t.forward_ms:.1f}ms "
           f"bwd={t.backward_ms:.1f}ms "
           f"comm={t.communication_ms:.1f}ms "
           f"data={t.data_loading_ms:.1f}ms"
       )

Recommendations
---------------

``ProfileResult.recommendations`` is a list of ``Recommendation`` objects. Some
are flagged ``automatic`` and can be applied directly:

.. code-block:: python

   for rec in result.recommendations:
       tag = " [auto]" if rec.automatic else ""
       print(f"- {rec.description}{tag}")
       if rec.expected_improvement:
           print(f"    expected: {rec.expected_improvement}")

   # Apply all automatic recommendations; returns a new DistributedModel
   optimized_model = result.apply_recommendations(dist_model)

You can also call the helpers directly:

.. code-block:: python

   from distensor.profiling import (
       analyze_bottleneck,
       generate_recommendations,
       apply_recommendations,
   )

Serialization
-------------

``ProfileResult`` round-trips to JSON-compatible dicts:

.. code-block:: python

   import json

   with open("profile.json", "w") as f:
       json.dump(result.to_dict(), f)

   from distensor.profiling import ProfileResult
   with open("profile.json") as f:
       restored = ProfileResult.from_dict(json.load(f))

See Also
--------

- :doc:`performance-tuning` - Apply profiling insights
- :doc:`/architecture/optimization/benchmarking` - Benchmarking methodology
