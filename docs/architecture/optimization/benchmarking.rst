Benchmarking
============

.. note::

   A dedicated benchmarking subsystem (``distensor.benchmarks`` module,
   ``make benchmark*`` targets, baseline comparison harness) is not yet
   implemented. This page is a placeholder.

   For today, performance measurement is done through two existing paths:

   - :doc:`/architecture/supporting-systems/mesh-profiling` -
     ``distensor.profiling.profile_training`` runs a short pass on a real
     ``DistributedModel`` and returns throughput, per-step timing, a
     bottleneck classification, and actionable recommendations.
   - :doc:`opportunities` - catalogue of optimization targets and the
     measurement signals that justify working on each one.

   When a benchmark suite lands, it will live under ``distensor/benchmarks/``
   with Make targets and sandbox scenarios; update this page at that time.

See Also
--------

- :doc:`opportunities` - Optimization targets
- :doc:`/architecture/supporting-systems/mesh-profiling` - Runtime profiling API
