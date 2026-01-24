Profiling
=========

Profile and analyze training performance.

.. seealso::

   Module reference: :doc:`/modules/profiling`

Quick Profiling
---------------

Profile a training run:

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(trainer, loader, num_steps=100)
   print(result.summary())

ProfileResult
-------------

The result contains detailed timing information:

.. code-block:: python

   # Overall metrics
   print(f"Throughput: {result.samples_per_second:.1f} samples/sec")
   print(f"Tokens/sec: {result.tokens_per_second:.1f}")
   print(f"Avg step time: {result.avg_step_time_ms:.1f}ms")

   # Phase breakdown
   print(f"Forward: {result.avg_forward_time_ms:.1f}ms ({result.forward_pct:.1%})")
   print(f"Backward: {result.avg_backward_time_ms:.1f}ms ({result.backward_pct:.1%})")
   print(f"DP sync: {result.avg_dp_sync_time_ms:.1f}ms ({result.dp_sync_pct:.1%})")
   print(f"Optimizer: {result.avg_optimizer_time_ms:.1f}ms ({result.optimizer_pct:.1%})")

   # Communication
   print(f"TP AllReduce avg: {result.tp_sync_avg_ms:.2f}ms")
   print(f"TP AllReduce p99: {result.tp_sync_p99_ms:.2f}ms")
   print(f"PP transfer avg: {result.pp_transfer_avg_ms:.2f}ms")

   # Memory
   print(f"Peak memory: {result.peak_memory_gb:.2f}GB")
   print(f"Activation memory: {result.activation_memory_gb:.2f}GB")

   # GPU utilization
   print(f"GPU utilization: {result.avg_gpu_utilization:.1%}")
   print(f"GPU memory utilization: {result.avg_gpu_memory_utilization:.1%}")

Timeline Visualization
----------------------

Generate a visual timeline:

.. code-block:: python

   # Open interactive timeline viewer
   result.visualize()

   # Or export to file
   result.export_trace("profile_trace.json")

The trace can be viewed in Chrome's ``chrome://tracing`` or Perfetto.

Per-Stage Analysis
------------------

Analyze pipeline stage performance:

.. code-block:: python

   for stage_id, stage_result in result.stage_results.items():
       print(f"\nStage {stage_id}:")
       print(f"  Forward: {stage_result.avg_forward_ms:.1f}ms")
       print(f"  Backward: {stage_result.avg_backward_ms:.1f}ms")
       print(f"  Idle: {stage_result.avg_idle_ms:.1f}ms ({stage_result.idle_pct:.1%})")

Bottleneck Detection
--------------------

Identify performance bottlenecks:

.. code-block:: python

   from distensor.profiling import identify_bottlenecks

   bottlenecks = identify_bottlenecks(result)
   for b in bottlenecks:
       print(f"Bottleneck: {b.category}")
       print(f"  Impact: {b.impact_pct:.1%} of step time")
       print(f"  Suggestion: {b.recommendation}")

Recommendations
---------------

Get optimization recommendations:

.. code-block:: python

   from distensor.profiling import get_recommendations

   recs = get_recommendations(result)
   for rec in recs:
       print(f"\n{rec.category}: {rec.title}")
       print(f"  Current: {rec.current_value}")
       print(f"  Suggested: {rec.suggested_value}")
       print(f"  Expected improvement: {rec.expected_improvement}")

Continuous Profiling
--------------------

Profile during production training:

.. code-block:: python

   from distensor.training import TrainingCallback
   from distensor.profiling import StepProfiler

   class ProfilingCallback(TrainingCallback):
       def __init__(self, profile_every: int = 1000):
           self.profiler = StepProfiler()
           self.profile_every = profile_every

       def on_step_begin(self, trainer, step: int) -> None:
           if step % self.profile_every == 0:
               self.profiler.start()

       def on_step_end(self, trainer, step: int, result) -> None:
           if step % self.profile_every == 0:
               profile = self.profiler.stop()
               print(f"Step {step}: {profile.total_ms:.1f}ms")

Comparing Configurations
------------------------

Compare different parallelism configurations:

.. code-block:: python

   from distensor.profiling import compare_profiles

   # Profile with different configs
   result_dp4 = profile_training(trainer_dp4, loader, num_steps=100)
   result_dp8 = profile_training(trainer_dp8, loader, num_steps=100)

   # Compare
   comparison = compare_profiles(result_dp4, result_dp8, labels=["DP=4", "DP=8"])
   print(comparison.summary())
   comparison.plot()

Memory Profiling
----------------

Detailed memory analysis:

.. code-block:: python

   from distensor.profiling import profile_memory

   mem_result = profile_memory(trainer, loader, num_steps=10)

   print(f"Peak memory: {mem_result.peak_gb:.2f}GB")
   print(f"Model params: {mem_result.params_gb:.2f}GB")
   print(f"Optimizer state: {mem_result.optimizer_gb:.2f}GB")
   print(f"Activations: {mem_result.activations_gb:.2f}GB")
   print(f"Gradients: {mem_result.gradients_gb:.2f}GB")

See Also
--------

- :doc:`performance-tuning` - Apply profiling insights
- :doc:`/architecture/optimization/benchmarking` - Benchmarking methodology
