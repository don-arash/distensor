Runbooks
========

Operational guides for trainers using disTensor to run distributed training jobs.
These runbooks cover the complete training job lifecycle, from setup to fault recovery.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   getting-started/concepts
   getting-started/quickstart
   getting-started/environment
   getting-started/cloud-install-test

.. toctree::
   :maxdepth: 2
   :caption: Training Lifecycle

   training-lifecycle/model-setup
   training-lifecycle/sharding-strategies
   training-lifecycle/data-loading
   training-lifecycle/training-loop
   training-lifecycle/loss-functions
   training-lifecycle/optimizer-config

.. toctree::
   :maxdepth: 2
   :caption: Job Management

   job-management/cloud-api
   job-management/worker-allocation
   job-management/monitoring
   job-management/cost-and-billing

.. toctree::
   :maxdepth: 2
   :caption: Fault Management

   fault-management/checkpointing
   fault-management/recovery
   fault-management/troubleshooting
   fault-management/debugging-misconfiguration

.. toctree::
   :maxdepth: 2
   :caption: Providers

   providers/install-macos
   providers/install-linux
   providers/tui
   providers/earnings-and-trust

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics

   advanced/performance-tuning
   advanced/pick-your-parallelism
   advanced/custom-callbacks
   advanced/profiling
   advanced/numerical-correctness
