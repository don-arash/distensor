Component Reference
===================

Quick reference to all disTensor modules with links to detailed documentation.

Core Modules
------------

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Module
     - Description
     - Documentation
   * - ``distensor.hub``
     - gRPC control plane, topology, job lifecycle
     - :doc:`/modules/hub`
   * - ``distensor.cloud``
     - HTTP API, billing, allocations
     - :doc:`/modules/cloud`
   * - ``distensor.training``
     - Training orchestration, pipeline schedules
     - :doc:`/modules/training`
   * - ``distensor.node``
     - Compute worker daemon
     - :doc:`/modules/node`

Model & Optimization
--------------------

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Module
     - Description
     - Documentation
   * - ``distensor.nn``
     - Distributed model wrappers
     - :doc:`/modules/nn`
   * - ``distensor.optim``
     - Distributed optimizers
     - :doc:`/modules/optim`
   * - ``distensor.data``
     - Distributed data loading
     - :doc:`/modules/data`

Communication
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Module
     - Description
     - Documentation
   * - ``distensor.comm``
     - gRPC client/server, connection pooling
     - :doc:`/modules/comm`
   * - ``distensor.sync``
     - Synchronization primitives, process groups
     - :doc:`/modules/sync`
   * - ``distensor.primitives``
     - Low-level collective operations
     - :doc:`/modules/primitives`
   * - ``distensor.proto``
     - Protocol buffer definitions
     - :doc:`/modules/proto`

Infrastructure
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 50 30

   * - Module
     - Description
     - Documentation
   * - ``distensor.graph``
     - Computation graph analysis
     - :doc:`/modules/graph`
   * - ``distensor.mesh``
     - Mesh topology, device placement
     - :doc:`/modules/mesh`
   * - ``distensor.checkpoint``
     - Distributed checkpointing
     - :doc:`/modules/checkpoint`
   * - ``distensor.profiling``
     - Performance profiling
     - :doc:`/modules/profiling`
   * - ``distensor.auth``
     - Authentication utilities
     - :doc:`/modules/auth`

Architecture Documentation
--------------------------

For architectural overviews, see:

- :doc:`system-design/overview` - High-level system architecture
- :doc:`control-plane/hub` - Hub architecture
- :doc:`control-plane/cloud` - Cloud architecture
- :doc:`training-stack/training-module` - Training module architecture
- :doc:`data-plane/sync-patterns` - Synchronization patterns
- :doc:`worker-nodes/node-architecture` - Worker node architecture
