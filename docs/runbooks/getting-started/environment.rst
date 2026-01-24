Environment Setup
=================

Configure your environment for disTensor training.

Environment Variables
---------------------

For cloud deployments, configure these environment variables:

.. code-block:: bash

   # Required for Cloud API
   export DISTENSOR_API_ENDPOINT=http://localhost:8000
   export DISTENSOR_API_KEY=dst_your_api_key

   # Required for Hub connectivity
   export DISTENSOR_HUB_ENDPOINT=localhost:50051

   # Optional: Run ID for job tracking
   export DISTENSOR_RUN_ID=run_abc123

Local Development
-----------------

For local development and testing:

.. code-block:: bash

   # Install with trainer extras
   pip install distensor[trainer]

   # Start local sandbox
   make sandbox-up

   # Run with local mode (no network)
   python -c "import distensor; distensor.init(mode='local')"

Cloud Sandbox
-------------

For end-to-end testing with cloud infrastructure:

.. code-block:: bash

   # Start cloud sandbox (Hub + Cloud API + Workers)
   make sandbox-cloud-up
   make sandbox-cloud-migrate

   # Seed a development user
   python scripts/seed_dev_user.py

   # Configure environment
   export DISTENSOR_HUB_ENDPOINT=localhost:50051
   export DISTENSOR_API_ENDPOINT=http://localhost:8000
   export DISTENSOR_API_KEY=dst_dev_key

Production
----------

For production deployments:

.. code-block:: bash

   # TLS configuration (recommended)
   export DISTENSOR_TLS_CERT=/path/to/cert.pem
   export DISTENSOR_TLS_KEY=/path/to/key.pem

   # Authentication
   export DISTENSOR_API_KEY=dst_prod_key

   # Endpoints
   export DISTENSOR_HUB_ENDPOINT=hub.distensor.io:50051
   export DISTENSOR_API_ENDPOINT=https://api.distensor.io

See Also
--------

- :doc:`quickstart` - First steps with disTensor
- :doc:`concepts` - Key concepts and terminology
