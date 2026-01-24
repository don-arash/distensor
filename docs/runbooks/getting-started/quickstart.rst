Quickstart
==========

Get up and running with disTensor in minutes.

Installation
------------

.. code-block:: bash

   # Base install
   pip install distensor

   # With trainer extras (recommended)
   pip install distensor[trainer]

Initialize a Session
--------------------

.. code-block:: python

   import distensor

   # Connect to the mesh
   distensor.init(hub_endpoint="localhost:50051")

   # Check available workers
   mesh = distensor.query_mesh()
   print(f"Available workers: {mesh.available_workers}")

Environment Variables
---------------------

For cloud deployments, configure these environment variables:

.. code-block:: bash

   export DISTENSOR_HUB_ENDPOINT=localhost:50051
   export DISTENSOR_API_ENDPOINT=http://localhost:8000
   export DISTENSOR_API_KEY=dst_your_api_key

Next Steps
----------

- :doc:`training_loop` - Wrap your existing training code
- :doc:`jobs` - Create and manage runs via the Cloud API
- :doc:`monitoring` - Monitor progress and metrics
