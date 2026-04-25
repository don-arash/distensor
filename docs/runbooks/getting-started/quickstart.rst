Quickstart
==========

You've seen the home-page tour of a full disTensor training run. This page
is the short companion: install the SDK, set credentials, and confirm the
mesh is reachable. For the end-to-end model + sharding + ``trainer.run()``
walkthrough, follow the runbooks under :doc:`../training-lifecycle/training-loop`.

Installation
------------

.. code-block:: bash

   # Trainer SDK (from PyPI)
   pip install distensor

   # Or with uv
   uv pip install distensor

For compute providers, see :doc:`../providers/install-macos`.

Credentials
-----------

Cloud and sandbox modes require an API key. Set
``DISTENSOR_API_KEY`` (and optionally ``DISTENSOR_HUB_ENDPOINT``) in your
environment — full setup, including TLS variables and the credentials
file fallback, lives in :doc:`environment`.

Confirm the Mesh
----------------

.. code-block:: python

   import distensor as ds

   # Local mode — simulated mesh, no hub or API key needed.
   ds.init(mode="local")

   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")

For cloud mode, after exporting ``DISTENSOR_API_KEY``:

.. code-block:: python

   ds.init(mode="cloud")
   mesh = ds.query_mesh()

Next Steps
----------

- :doc:`concepts` — vocabulary used throughout the runbooks
- :doc:`environment` — environment variables, credentials, TLS
- :doc:`../training-lifecycle/training-loop` — wrap your existing PyTorch loop
- :doc:`../job-management/cloud-api` — create and manage runs via the Cloud API
- :doc:`../job-management/monitoring` — monitor progress and metrics

.. seealso::

   First-run errors out of :class:`~distensor.nn.DistributedModel` or
   :class:`~distensor.ParallelConfig`? See
   :doc:`../fault-management/debugging-misconfiguration` for the error
   message → cause → fix table.
