Architecture
============

Internal documentation for disTensor maintainers and contributors.
This section covers system design, implementation details, and optimization opportunities.

.. toctree::
   :maxdepth: 2
   :caption: System Design

   system-design/context
   system-design/overview
   system-design/design-principles
   system-design/execution-modes

.. toctree::
   :maxdepth: 2
   :caption: Control Plane

   control-plane/hub
   control-plane/cloud

.. toctree::
   :maxdepth: 2
   :caption: Data Plane

   data-plane/sync-patterns
   data-plane/communication
   data-plane/primitives
   data-plane/numerical-correctness

.. toctree::
   :maxdepth: 2
   :caption: Training Stack

   training-stack/training-module
   training-stack/model-distribution
   training-stack/optimizer

.. toctree::
   :maxdepth: 2
   :caption: Worker Nodes

   worker-nodes/node-architecture
   worker-nodes/services

.. toctree::
   :maxdepth: 2
   :caption: Supporting Systems

   supporting-systems/checkpoint
   supporting-systems/data-loading
   supporting-systems/graph-analysis
   supporting-systems/mesh-profiling

.. toctree::
   :maxdepth: 2
   :caption: Optimization

   optimization/opportunities
   optimization/benchmarking

.. toctree::
   :maxdepth: 2
   :caption: Contributor Workflow

   contributing/versioning

.. toctree::
   :maxdepth: 1
   :caption: Decisions

   decisions/index

.. toctree::
   :maxdepth: 1
   :caption: Reference

   components
