Graph Analysis
==============

Model analysis and partitioning.

.. seealso::

   Module reference: :doc:`/modules/graph`

Overview
--------

The graph module analyzes PyTorch models for optimal partitioning:

.. mermaid::

   flowchart TB
       subgraph Analysis["Graph Analysis"]
           PM[PyTorch Model]
           GT[GraphTracer]
           CG[Computation Graph]
           GA[GraphAnalyzer]
           
           subgraph Metrics
               PC[Parameter counts]
               FL[FLOP estimates]
               ME[Memory estimates]
               CP[Communication patterns]
           end
           
           PP[PartitionPlan]
           SA[Stage assignments]
           TS[TP sharding]
           
           PM --> GT
           GT --> CG
           CG --> GA
           GA --> Metrics
           Metrics --> PP
           PP --> SA
           PP --> TS
       end
       
       style Analysis fill:#e3f2fd
       style Metrics fill:#fff3e0

GraphTracer
-----------

Traces model to extract computation graph:

.. code-block:: python

   from distensor.graph import GraphTracer

   tracer = GraphTracer()
   graph = tracer.trace(model, example_input)

   # Graph contains nodes for each operation
   for node in graph.nodes:
       print(f"{node.name}: {node.op_type}, inputs={node.inputs}")

GraphAnalyzer
-------------

Analyzes graph for partitioning decisions:

.. code-block:: python

   from distensor.graph import GraphAnalyzer

   analyzer = GraphAnalyzer(graph)

   # Per-layer statistics
   stats = analyzer.get_layer_stats()
   for layer, s in stats.items():
       print(f"{layer}: params={s.param_count}, flops={s.flops}")

   # Memory requirements
   mem = analyzer.estimate_memory(batch_size=32, sequence_length=512)
   print(f"Activation memory: {mem.activations_gb:.2f}GB")
   print(f"Peak memory: {mem.peak_gb:.2f}GB")

PartitionPlan
-------------

Generates optimal partitioning:

.. code-block:: python

   from distensor.graph import create_partition_plan

   plan = create_partition_plan(
       graph=graph,
       num_stages=4,
       tp_degree=2,
       balance_strategy="flops",  # or "memory", "params"
   )

   print(plan.stage_mapping)
   print(plan.tp_spec)

**Balance Strategies**:

- ``flops``: Balance compute across stages
- ``memory``: Balance activation memory
- ``params``: Balance parameter count

Estimator
---------

Estimates execution time and resources:

.. code-block:: python

   from distensor.graph import Estimator

   estimator = Estimator(graph, device_profile="A100")

   # Forward time per stage
   times = estimator.estimate_stage_times(plan)
   for stage, t in times.items():
       print(f"Stage {stage}: {t.forward_ms:.1f}ms fwd, {t.backward_ms:.1f}ms bwd")

   # Communication overhead
   comm = estimator.estimate_communication(plan)
   print(f"TP AllReduce: {comm.tp_bytes_per_step / 1e6:.1f}MB/step")
   print(f"PP Transfer: {comm.pp_bytes_per_step / 1e6:.1f}MB/step")

Visualization
-------------

Visualize the computation graph:

.. code-block:: python

   from distensor.graph import visualize_graph

   visualize_graph(graph, output_path="graph.html")

   # With partition overlay
   visualize_graph(graph, partition_plan=plan, output_path="partitioned_graph.html")

See Also
--------

- :doc:`mesh-profiling` - Mesh feasibility analysis
- :doc:`/architecture/training-stack/model-distribution` - Distribution implementation
