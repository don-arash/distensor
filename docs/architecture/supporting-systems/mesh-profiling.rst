Mesh Profiling
==============

Mesh analysis, feasibility, and cost estimation.

.. seealso::

   Module references:

   - :doc:`/modules/mesh`
   - :doc:`/modules/profiling`

Mesh Module
-----------

Analyzes available workers and network topology:

.. mermaid::

   flowchart TB
       subgraph Mesh["Mesh Analysis"]
           WP[Worker Pool]
           MD["MeshDiscovery<br/>Available workers, capabilities"]
           FA["FeasibilityAnalyzer<br/>Can we run this config?"]
           CE["CostEstimator<br/>Expected time, cost"]
           
           WP --> MD
           MD --> FA
           FA --> CE
       end
       
       style Mesh fill:#e3f2fd

Feasibility Analysis
--------------------

Check if a parallel config can run on available workers:

.. code-block:: python

   from distensor.mesh import analyze_feasibility

   result = analyze_feasibility(
       parallel_config=config,
       model_info=model_info,
       available_workers=workers,
   )

   if result.feasible:
       print(f"Can run with {result.worker_assignment}")
   else:
       print(f"Cannot run: {result.reason}")
       print(f"Suggestions: {result.suggestions}")

**Checks**:

- Sufficient worker count (dp × tp × pp)
- GPU memory per shard
- Network topology (TP workers should be co-located)

Cost Estimation
---------------

Estimate training time and cost:

.. code-block:: python

   from distensor.mesh import estimate_cost

   estimate = estimate_cost(
       parallel_config=config,
       model_info=model_info,
       worker_assignment=assignment,
       total_steps=10000,
   )

   print(f"Estimated time: {estimate.total_hours:.1f} hours")
   print(f"Estimated cost: ${estimate.total_cost:.2f}")
   print(f"Throughput: {estimate.samples_per_second:.1f} samples/sec")

Profiling Module
----------------

Runtime performance profiling:

.. code-block:: python

   from distensor.profiling import profile_training, ProfileResult

   result = profile_training(trainer, loader, num_steps=100)

**ProfileResult contents**:

- ``samples_per_second``: Training throughput
- ``avg_step_time_ms``: Average step duration
- ``forward_pct``, ``backward_pct``: Time breakdown
- ``tp_sync_avg_ms``: TP AllReduce latency
- ``stage_results``: Per-stage timing

Bottleneck Detection
--------------------

Identify performance bottlenecks:

.. code-block:: python

   from distensor.profiling import identify_bottlenecks

   bottlenecks = identify_bottlenecks(result)

   for b in bottlenecks:
       print(f"{b.category}: {b.impact_pct:.1%} impact")
       print(f"  Recommendation: {b.recommendation}")

**Common bottlenecks**:

- Pipeline bubble (idle stages)
- TP AllReduce latency
- Data loading stalls
- Memory pressure

Recommendations
---------------

Get optimization suggestions:

.. code-block:: python

   from distensor.profiling import get_recommendations

   recs = get_recommendations(result)

   for rec in recs:
       print(f"{rec.title}")
       print(f"  Current: {rec.current_value}")
       print(f"  Suggested: {rec.suggested_value}")

See Also
--------

- :doc:`graph-analysis` - Model analysis
- :doc:`/runbooks/advanced/profiling` - Profiling guide
- :doc:`/runbooks/advanced/performance-tuning` - Tuning guide
