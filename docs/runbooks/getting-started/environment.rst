Environment Setup
=================

Configure your environment for disTensor training.

Environment Variables
---------------------

For cloud deployments, configure these environment variables:

.. code-block:: bash

   # Required — trainer API key (dt_u_...) or provider API key (dt_p_...).
   # Legacy dst_live_/dst_test_/dst_dev_ keys are still accepted during
   # the transition to the v2 key format.
   export DISTENSOR_API_KEY=dt_u_your_api_key

   # Optional — overrides the default hub endpoint.
   # Sandbox defaults to localhost:50051.
   export DISTENSOR_HUB_ENDPOINT=<your-hub-server>:50051

Local Development
-----------------

For local development and testing:

.. code-block:: bash

   # Full dev setup (editable install + proto generation)
   make dev

   # Start local sandbox
   make sandbox-up

   # Run with local mode (no network)
   python -c "import distensor as ds; ds.init(mode='local')"

Cloud Sandbox
-------------

For end-to-end testing with cloud infrastructure:

.. code-block:: bash

   # Start cloud sandbox (Hub + Cloud API + Workers)
   make sandbox-cloud-up
   make sandbox-cloud-migrate

   # Seed a development user
   make sandbox-cloud-seed

   # Configure environment
   export DISTENSOR_HUB_ENDPOINT=localhost:50051
   export DISTENSOR_API_KEY=dt_u_dev_key

Production
----------

For production deployments, point the trainer at your hub and supply
the API key issued by the cloud control plane:

.. code-block:: bash

   export DISTENSOR_API_KEY=dt_u_your_prod_key
   export DISTENSOR_HUB_ENDPOINT=<your-hub-server>:50051

TLS for the trainer→hub gRPC channel is opt-in:

.. code-block:: bash

   export DISTENSOR_HUB_TLS=1                                  # use system trust store
   export DISTENSOR_HUB_TLS_CA=/etc/distensor/hub-ca.pem       # pin to a private CA (optional)

See Also
--------

- :doc:`quickstart` - First steps with disTensor
- :doc:`concepts` - Key concepts and terminology
