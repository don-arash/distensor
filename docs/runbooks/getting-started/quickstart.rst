Quickstart
==========

Get up and running with disTensor in minutes.

Installation
------------

.. code-block:: bash

   # Trainer SDK (from PyPI)
   pip install distensor

   # Or with uv
   uv pip install distensor

For compute providers, see :doc:`../providers/install-macos`.

Initialize a Session
--------------------

.. code-block:: python

   import distensor as ds

   # Local mode — simulated mesh, no hub needed
   ds.init(mode="local")

   # Check available workers
   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")

For cloud mode, provide an API key:

.. code-block:: python

   ds.init(mode="cloud", api_key="dt_u_...")

Environment Variables
---------------------

For cloud deployments, configure these environment variables:

.. code-block:: bash

   export DISTENSOR_API_KEY=dt_u_your_api_key
   export DISTENSOR_HUB_ENDPOINT=<your-hub-server>:50051

Next Steps
----------

- :doc:`../training-lifecycle/training-loop` - Wrap your existing training code
- :doc:`../job-management/cloud-api` - Create and manage runs via the Cloud API
- :doc:`../job-management/monitoring` - Monitor progress and metrics

.. seealso::

   First-run errors out of :class:`~distensor.nn.DistributedModel` or
   :class:`~distensor.ParallelConfig`? See
   :doc:`../fault-management/debugging-misconfiguration` for the error
   message → cause → fix table.
