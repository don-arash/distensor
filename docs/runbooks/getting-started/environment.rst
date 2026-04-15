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

TLS for the worker→hub and trainer→hub gRPC channel is opt-in.  Two
equivalent ways to enable it:

* **CLI flag** — ``--tls`` enables TLS with the system trust store;
  ``--tls-ca <path>`` enables TLS pinned to a custom CA bundle (useful
  for self-signed dev hub certs).  Available on ``python -m
  distensor.node`` and ``distensor-server run``.

* **Environment variables** — ``DISTENSOR_HUB_TLS=1`` (truthy) enables
  TLS with system roots; ``DISTENSOR_HUB_TLS_CA=<path>`` pins to a
  custom CA and implies ``DISTENSOR_HUB_TLS=1``.  These are honored by
  every trainer-side hub-client construction site (``Trainer``,
  ``ds.query_mesh``, allocation, sandbox orchestrator) via the
  ``distensor.comm.client_config_for_hub`` helper, so a trainer
  process running in the same container as the worker only needs the
  env vars to be present for both to speak TLS.

.. code-block:: bash

   # Trainer + worker, both speaking TLS to a remote hub:
   export DISTENSOR_HUB_ENDPOINT=hub.example.com:443
   export DISTENSOR_HUB_TLS=1
   # ...and pin to a non-public CA bundle if the hub's cert is private:
   export DISTENSOR_HUB_TLS_CA=/etc/distensor/hub-ca.pem

The hub server itself terminates TLS via ``--tls-cert`` / ``--tls-key``
on ``python -m distensor.hub``, or via ``DISTENSOR_HUB_TLS_CERT_PATH``
/ ``DISTENSOR_HUB_TLS_KEY_PATH`` env vars.  In container environments
the cloud entrypoint at ``docker/entrypoint.cloud.sh`` also accepts
full PEM payloads via ``DISTENSOR_HUB_TLS_CERT`` /
``DISTENSOR_HUB_TLS_KEY`` (it materializes them to disk and passes the
paths to the hub) — handy when the deployment platform stores secrets
as env vars rather than mounted files.

See Also
--------

- :doc:`quickstart` - First steps with disTensor
- :doc:`concepts` - Key concepts and terminology
