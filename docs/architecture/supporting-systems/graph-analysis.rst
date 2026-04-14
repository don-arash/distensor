Graph Analysis
==============

Model tracing and analysis built on ``torch.fx``.

.. seealso::

   Module reference: :doc:`/modules/graph`

Overview
--------

The ``distensor.graph`` package traces a PyTorch model, classifies nodes,
estimates per-node FLOPs and memory, and exposes the analyzed graph for
downstream partitioning and sharding validation.

.. mermaid::

   flowchart TB
       subgraph Analysis["distensor.graph"]
           PM[PyTorch Model]
           TM["trace_model()<br/>(torch.fx.symbolic_trace)"]
           FX[fx.GraphModule]
           GA[GraphAnalyzer]
           AG[AnalyzedGraph]

           subgraph Metrics
               PC[total_params]
               FL[total_flops]
               ME[peak_memory_bytes]
               NL[nodes: NodeInfo]
           end

           PM --> TM --> FX --> GA --> AG --> Metrics
       end

       style Analysis fill:#e3f2fd
       style Metrics fill:#fff3e0

trace_model
-----------

Strict FX tracing with actionable diagnostics on failure:

.. code-block:: python

   from distensor.graph import trace_model, is_traceable, get_graph_signature

   if not is_traceable(model):
       ...

   traced = trace_model(model, concrete_args=None)  # fx.GraphModule
   signature = get_graph_signature(traced)          # {"inputs", "outputs", "num_nodes"}

``trace_model`` raises ``distensor.core.exceptions.TraceabilityError`` with
model class, problematic module (when identifiable), and a suggestion for
fixing the common failure modes (data-dependent control flow, dynamic
``getattr``, unsupported ops, meta-device tensors).

GraphAnalyzer
-------------

Traces the model and produces an ``AnalyzedGraph``:

.. code-block:: python

   import torch
   from distensor.graph import GraphAnalyzer

   analyzer = GraphAnalyzer(model, concrete_args=None)
   result = analyzer.analyze(
       example_input=torch.randn(1, 512),  # optional; enables shape inference
       dtype=torch.float32,
   )

   print(result.total_params, result.total_flops, result.peak_memory_bytes)
   for node in result.nodes:
       print(node.name, node.category, node.estimated_flops)

``AnalyzedGraph`` fields:

- ``fx_graph``: the traced ``fx.Graph``
- ``nodes``: ``list[NodeInfo]`` (name, category, module_name, target,
  estimated_flops, estimated_memory_bytes, input_shapes, output_shape)
- ``total_params``, ``total_flops``, ``peak_memory_bytes``
- ``module_list``: module names in execution order
- ``parameter_shapes``: ``{param_name: shape}``

Additional analyzer helpers:

.. code-block:: python

   critical_path = analyzer.get_critical_path()         # list[NodeInfo]
   flop_share = analyzer.get_compute_distribution()      # {module: fraction}
   mem_bytes = analyzer.get_memory_distribution()        # {module: bytes}

Resource Estimation
-------------------

Low-level helpers used by the analyzer are exported for direct use:

.. code-block:: python

   from distensor.graph import (
       estimate_linear_flops,
       estimate_matmul_flops,
       estimate_attention_flops,
       estimate_conv2d_flops,
       estimate_embedding_flops,
       estimate_norm_flops,
       estimate_activation_flops,
       estimate_tensor_memory,
       estimate_node_resources,
       get_dtype_bytes,
   )

Partition and Sharding Types
----------------------------

The graph package owns the canonical types used by the partition plan and
tensor-parallel specification at the graph level:

.. code-block:: python

   from distensor.graph import (
       PartitionPlan,
       StageDefinition,
       StageMapping,
       TensorParallelSpec,
       TensorShardSpec,
       ShardDimension,
       GatherMode,
       WorkerAssignment,
   )

These are distinct from the user-facing ``distensor.nn.sharding`` spec and
stage mapping; see :doc:`/architecture/training-stack/model-distribution`.

Validation
----------

.. code-block:: python

   from distensor.graph import (
       validate_stage_mapping,
       validate_tensor_spec,
       detect_tied_weights,
       ValidationError,
   )

Visualization
-------------

Render the traced graph for inspection:

.. code-block:: python

   from distensor.graph import generate_graph_dot, generate_graph_mermaid

   dot_source = generate_graph_dot(result)
   mermaid_source = generate_graph_mermaid(result)

See Also
--------

- :doc:`mesh-profiling` - Mesh feasibility and runtime profiling
- :doc:`/architecture/training-stack/model-distribution` - User-facing
  ``StageMapping`` / ``ShardingSpec`` and how shards are built
