Mesh and Profiling
==================

Mesh discovery, feasibility, cost estimation, and runtime profiling.

.. seealso::

   Module references:

   - :doc:`/modules/mesh`
   - :doc:`/modules/profiling`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Mesh["distensor.mesh"]
           QM["query_mesh() -> MeshInfo"]
           CA["check_availability() -> Availability"]
           PM["profile_model() -> ModelProfile"]
           AF["analyze_config_feasibility() -> FeasibilityReport"]
           EC["estimate_cost() -> CostEstimate"]
           PP["plan_parallelism() / plan_and_allocate()"]
           QM --> CA --> AF --> EC
           PM --> AF
           PM --> EC
       end

       subgraph Prof["distensor.profiling"]
           PT["profile_training() -> ProfileResult"]
           AB["analyze_bottleneck() -> BottleneckAnalysis"]
           GR["generate_recommendations() -> list[Recommendation]"]
           AR["apply_recommendations()"]
           PT --> AB --> GR --> AR
       end

       style Mesh fill:#e3f2fd
       style Prof fill:#e8f5e9

Mesh Discovery
--------------

``distensor.mesh`` queries the hub for live worker state. Results are
cached with a short TTL.

.. code-block:: python

   import distensor as ds

   ds.init(mode="sandbox", api_key="...")
   mesh = ds.query_mesh()             # MeshInfo
   print(mesh.available_workers, mesh.gpu_breakdown, mesh.region_breakdown)

   avail = ds.check_availability(config)  # Availability (real-time, no cache)

For scaled allocation against large meshes use ``plan_parallelism`` or the
combined ``plan_and_allocate``:

.. code-block:: python

   from distensor.hub.planner import ModelSpecs

   alloc = ds.plan_and_allocate(
       run_id="job-123",
       model_specs=ModelSpecs(num_params=7_000_000_000, dtype="bf16",
                              optimizer_strategy="zero3"),
       target_global_batch=128,
       compute_backends=["cuda"],
   )

Model Profiling
---------------

Static profiler - works on CPU and on meta-device models:

.. code-block:: python

   import distensor as ds
   profile = ds.profile_model(model)  # ModelProfile

   print(profile.total_params, profile.trainable_params)
   print(profile.param_memory_bytes, profile.estimated_flops_per_sample)
   for name, layer in profile.layer_breakdown.items():
       print(name, layer.layer_type, layer.params, layer.memory_bytes)

   from distensor.mesh import estimate_training_memory
   mem = estimate_training_memory(profile, batch_size=32, optimizer="adam")
   # {"parameters", "gradients", "optimizer_state", "activations", "total"}

Feasibility Analysis
--------------------

Check whether a ``ParallelConfig`` fits the current mesh and memory budget:

.. code-block:: python

   from distensor.core import ParallelConfig

   report = ds.analyze_config_feasibility(
       model_profile=profile,
       parallel_config=ParallelConfig(data_parallel=4, pipeline_parallel=2),
       stage_mapping=None,                   # optional {stage_idx: [layer_names]}
       available_gpu_memory_gb=40.0,
   )

   if report.feasible:
       print(report.estimated_throughput, report.estimated_cost_per_hour)
   else:
       print(report.issues, report.warnings)

Checks performed: worker count vs. ``ParallelConfig.total_workers``,
per-stage memory vs. ``available_gpu_memory_gb``, TP-degree sanity (>8
warns), and PP degree vs. number of layers.

Cost Estimation
---------------

.. code-block:: python

   estimate = ds.estimate_cost(
       model,                     # nn.Module or ModelProfile
       parallel_config=config,
       num_steps=10_000,
       global_batch_size=128,
   )
   print(estimate.total_cost, estimate.duration, estimate.breakdown)

Runtime Profiling
-----------------

``distensor.profiling`` runs a short live pass on a ``DistributedModel``
and returns measurements plus an automated bottleneck classification.

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(
       model=dist_model,
       parallel_config=None,        # defaults to model.parallel_config
       data_loader=loader,          # synthetic data if None
       num_steps=10,
       warmup_steps=2,
       gpu_memory_capacity_gb=80.0,
   )

``ProfileResult`` exposes per-step timing (``StepTiming``), throughput,
stage utilization, and the classified bottleneck.

Bottleneck Analysis
-------------------

.. code-block:: python

   from distensor.profiling import analyze_bottleneck, classify_bottleneck

   analysis = analyze_bottleneck(result)   # BottleneckAnalysis
   # analysis.bottleneck_type: BottleneckType (MEMORY, NETWORK, PIPELINE, COMPUTE, ...)
   # analysis.score, analysis.details

Recommendations
---------------

.. code-block:: python

   from distensor.profiling import generate_recommendations, apply_recommendations

   recs = generate_recommendations(result)     # list[Recommendation]
   for rec in recs:
       print(rec.type, rec.description, rec.automatic)

   # Automatically apply safe config changes:
   new_model = apply_recommendations(dist_model, recs)

See Also
--------

- :doc:`graph-analysis` - Static model analysis
- :doc:`/architecture/optimization/opportunities` - Optimization catalogue
