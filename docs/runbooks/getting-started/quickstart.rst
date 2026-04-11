Quickstart
==========

Get up and running with disTensor in minutes.

Installation
------------

The package is served from the disTensor cloud API (not PyPI).

.. code-block:: bash

   # Trainer SDK
   pip install distensor --extra-index-url https://api.distensor.dev/install/simple/

   # Or with uv
   uv pip install distensor --extra-index-url https://api.distensor.dev/install/simple/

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

For cloud or production modes, provide an API key:

.. code-block:: python

   ds.init(mode="production", api_key="dt_u_...")

Environment Variables
---------------------

For cloud deployments, configure these environment variables. The hub
endpoint defaults to ``api.distensor.dev:443`` in production mode, so
you only need to override it if you're pointing at a self-hosted hub:

.. code-block:: bash

   export DISTENSOR_API_KEY=dt_u_your_api_key
   export DISTENSOR_HUB_ENDPOINT=api.distensor.dev:443  # optional override

Next Steps
----------

- :doc:`training_loop` - Wrap your existing training code
- :doc:`jobs` - Create and manage runs via the Cloud API
- :doc:`monitoring` - Monitor progress and metrics
