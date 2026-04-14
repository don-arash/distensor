Collective Primitives
=====================

Low-level collective operations.

.. seealso::

   Module reference: :doc:`/modules/primitives`

Overview
--------

The primitives module provides building blocks for distributed synchronization:

.. list-table::
   :header-rows: 1

   * - Primitive
     - Description
     - Use Case
   * - AllReduce
     - Reduce + broadcast
     - Gradient averaging
   * - AllGather
     - Gather from all ranks
     - Collecting sharded outputs
   * - ReduceScatter
     - Reduce + scatter
     - ZeRO gradient partitioning
   * - Scatter
     - Distribute from root
     - Distributing data
   * - Broadcast
     - Send from root to all
     - Parameter initialization

AllReduce
---------

Combine values from all ranks and distribute result to all:

.. mermaid::

   flowchart TB
       subgraph Before
           R0["Rank 0: [1, 2]"]
           R1["Rank 1: [3, 4]"]
           R2["Rank 2: [5, 6]"]
           R3["Rank 3: [7, 8]"]
       end
       
       AR["AllReduce (SUM)"]
       
       subgraph After
           A0["Rank 0: [16, 20]"]
           A1["Rank 1: [16, 20]"]
           A2["Rank 2: [16, 20]"]
           A3["Rank 3: [16, 20]"]
       end
       
       R0 --> AR
       R1 --> AR
       R2 --> AR
       R3 --> AR
       AR --> A0
       AR --> A1
       AR --> A2
       AR --> A3

Algorithms
^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Algorithm
     - Latency
     - Bandwidth
     - Best For
   * - Ring
     - O(n)
     - Optimal
     - Large tensors
   * - Tree
     - O(log n)
     - 2× optimal
     - Small tensors
   * - Butterfly
     - O(log n)
     - Optimal
     - Power-of-2 ranks
   * - Hierarchical
     - Variable
     - Optimal
     - Multi-node

AllGather
---------

Gather data from all ranks to all ranks:

.. mermaid::

   flowchart TB
       subgraph Before
           R0["Rank 0: [A]"]
           R1["Rank 1: [B]"]
           R2["Rank 2: [C]"]
           R3["Rank 3: [D]"]
       end
       
       AG["AllGather"]
       
       subgraph After
           A0["Rank 0: [A,B,C,D]"]
           A1["Rank 1: [A,B,C,D]"]
           A2["Rank 2: [A,B,C,D]"]
           A3["Rank 3: [A,B,C,D]"]
       end
       
       R0 --> AG
       R1 --> AG
       R2 --> AG
       R3 --> AG
       AG --> A0
       AG --> A1
       AG --> A2
       AG --> A3

Used for ZeRO-3 parameter gathering during forward/backward.

ReduceScatter
-------------

Reduce and scatter result (each rank gets a portion):

.. mermaid::

   flowchart TB
       subgraph Before
           R0["Rank 0: [1,2,3,4]"]
           R1["Rank 1: [5,6,7,8]"]
           R2["Rank 2: [9,10,11,12]"]
           R3["Rank 3: [13,14,15,16]"]
       end
       
       RS["ReduceScatter (SUM)"]
       
       subgraph After
           A0["Rank 0: [28]"]
           A1["Rank 1: [32]"]
           A2["Rank 2: [36]"]
           A3["Rank 3: [40]"]
       end
       
       R0 --> RS
       R1 --> RS
       R2 --> RS
       R3 --> RS
       RS --> A0
       RS --> A1
       RS --> A2
       RS --> A3

Used for ZeRO gradient partitioning.

Algorithm Registry
------------------

Algorithms are constructed by name via per-primitive factories, or
auto-selected for the current ``NetworkTopology``:

.. code-block:: python

   from distensor.primitives import (
       create_allreduce,
       get_allreduce,
       select_allreduce_algorithm,
       select_optimal_algorithm,
   )

   # Direct construction by name.
   allreduce = create_allreduce("ring")

   # Retrieve a registered instance.
   allreduce = get_allreduce("ring")

   # Heuristic selection by group size and tensor size.
   name = select_allreduce_algorithm(group_size=8, tensor_size_bytes=100 * 1024 * 1024)

   # Topology-aware optimal selection.
   name = select_optimal_algorithm(primitive="allreduce", topology=network_topology)

Analogous ``create_*`` / ``get_*`` / ``list_*_algorithms`` helpers exist
for AllGather, ReduceScatter, Scatter, and Broadcast.

Compression
-----------

Gradient compression is exposed through ``Compressor`` implementations
and the ``CompressedAllReduce`` wrapper:

.. code-block:: python

   from distensor.primitives import (
       CompressedAllReduce,
       create_allreduce,
       create_compressed_allreduce,
       create_compressor,
   )

   # Built-in compressors: "onebit", "topk", "randomk", "quantization".
   compressor = create_compressor("topk", k=1024)

   # Wrap any AllReduce implementation.
   compressed = CompressedAllReduce(
       base=create_allreduce("ring"),
       compressor=compressor,
   )

   # Or build the pair in one call.
   compressed = create_compressed_allreduce(base="ring", compressor="onebit")

Topology Awareness
------------------

Primitives can be topology-aware for hierarchical communication:

.. mermaid::

   flowchart TB
       subgraph Hierarchical["Hierarchical AllReduce"]
           IN1["Intra-node (NVLink)<br/>Fast local AllReduce"]
           INTER["Inter-node (InfiniBand)<br/>Cross-node AllReduce"]
           IN2["Intra-node (NVLink)<br/>Fast local broadcast"]
       end
       
       IN1 --> INTER
       INTER --> IN2

See Also
--------

- :doc:`sync-patterns` - Higher-level sync patterns
- :doc:`communication` - Transport layer
