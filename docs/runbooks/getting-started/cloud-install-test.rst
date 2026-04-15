Cloud Install Test Plan
=======================

End-to-end validation that the disTensor packages install from the cloud
PEP 503 index and that a trainer can connect to a provider through the hub.

Prerequisites
-------------

- The cloud stack is running (either locally via ``make sandbox-cloud-up``
  or on Railway/production).
- Python 3.10+ available on the host.

Set the cloud API base URL for the rest of this guide:

.. code-block:: bash

   # Railway staging
   CLOUD=https://console-development-b927.up.railway.app/api

   # Local Docker
   # CLOUD=http://localhost:8000

Step 1 — Install the trainer SDK
---------------------------------

Create a fresh virtual environment and install ``distensor`` from the cloud
package index.  No PyPI account or token is needed — the wheel is served
directly from the cloud API.

.. code-block:: bash

   mkdir -p /tmp/distensor-trainer-test && cd /tmp/distensor-trainer-test
   python3 -m venv .venv && source .venv/bin/activate
   pip install distensor --extra-index-url $CLOUD/install/simple/

Verify:

.. code-block:: bash

   python3 -c "import distensor as ds; print('version:', ds.__version__)"

Expected output::

   version: 0.1.0

Step 2 — Install the provider (node server)
--------------------------------------------

In a separate directory, install ``distensor-server``.  This pulls the
trainer SDK as a dependency.

.. code-block:: bash

   mkdir -p /tmp/distensor-provider-test && cd /tmp/distensor-provider-test
   python3 -m venv .venv && source .venv/bin/activate
   pip install distensor-server --extra-index-url $CLOUD/install/simple/

Verify:

.. code-block:: bash

   distensor-server --help

Step 3 — Start the provider
----------------------------

Point the provider at the hub.  When auth is disabled on the hub, pass any
``dt_p_`` prefixed key.

**Local Docker hub** (``make sandbox-cloud-up``):

.. code-block:: bash

   DISTENSOR_API_KEY=dt_p_test \
     distensor-server run \
       --hub localhost:50051 \
       --device cpu \
       --node-id test-provider-1 \
       --status-port 50054

**Remote hub fronted by a Railway TCP proxy** (the typical hosted
deployment).  Use the ``*.proxy.rlwy.net:<port>`` endpoint surfaced by
``railway domain`` on the hub service, and pass ``--tls`` plus
``--tls-ca`` pointing at the hub's CA certificate (download from
``$CLOUD/install/hub-ca.pem`` for development hubs, or use your own
private-CA bundle in production).

.. code-block:: bash

   curl -fsSL $CLOUD/install/hub-ca.pem -o /etc/distensor/hub-ca.pem

   DISTENSOR_API_KEY=dt_p_test \
     distensor-server run \
       --hub yamabiko.proxy.rlwy.net:33131 \
       --tls \
       --tls-ca /etc/distensor/hub-ca.pem \
       --device cpu \
       --node-id test-provider-1 \
       --status-port 50054

The same flags are available as environment variables
(``DISTENSOR_HUB_TLS=1``, ``DISTENSOR_HUB_TLS_CA=/etc/distensor/hub-ca.pem``)
for containerized deployments where the supervisor is launched without
an explicit command line.

You should see::

   ✓ Registered successfully: test-provider-1 @ test-provider-1:50052
     Hub connection established (TLS, with API key)
     Status: idle, ready for work

If the worker logs ``Hub connection established (insecure, with API key)``
against a remote hub, the ``--tls`` flag did not take effect — re-check
the env vars or the CLI invocation.

Verify the status endpoint:

.. code-block:: bash

   curl -s http://localhost:50054/status | python3 -m json.tool

Step 4 — Connect the trainer to the cloud
------------------------------------------

In the trainer venv (step 1), start Python and query the mesh.  The
trainer-side hub channel honors the same ``DISTENSOR_HUB_TLS`` /
``DISTENSOR_HUB_TLS_CA`` env vars as the worker, via
``distensor.comm.client_config_for_hub``, so the only difference between
local-Docker and remote-TLS is which env vars are set.

**Local Docker hub:**

.. code-block:: python

   import os
   import distensor as ds

   ds.reset()
   os.environ["DISTENSOR_HUB_ENDPOINT"] = "localhost:50051"
   ds.init(mode="cloud", api_key="dt_u_test")

   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")
   print(f"GPU breakdown: {mesh.gpu_breakdown}")

   ds.reset()

**Remote hub fronted by a Railway TCP proxy:**

.. code-block:: python

   import os
   import distensor as ds

   ds.reset()
   os.environ["DISTENSOR_HUB_ENDPOINT"] = "yamabiko.proxy.rlwy.net:33131"
   os.environ["DISTENSOR_HUB_TLS"] = "1"
   os.environ["DISTENSOR_HUB_TLS_CA"] = "/etc/distensor/hub-ca.pem"
   ds.init(mode="cloud", api_key="dt_u_test")

   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")
   print(f"GPU breakdown: {mesh.gpu_breakdown}")

   ds.reset()

Expected output (local Docker with 8 sandbox workers + 1 local provider)::

   Available workers: 9
   GPU breakdown: {'A100': 8, 'unknown': 1}

When running against a production hub with no sandbox workers, only the
providers you registered in step 3 will appear.

Step 5 — Install the TUI (optional)
------------------------------------

.. code-block:: bash

   pip install distensor-tui --extra-index-url $CLOUD/install/simple/
   distensor   # launches the terminal dashboard

The TUI reads from the provider status endpoint (``localhost:50054`` by
default) and does not depend on the ``distensor`` training SDK.

Cleanup
-------

.. code-block:: bash

   # Stop the provider (Ctrl-C in its terminal)

   # Remove test directories
   rm -rf /tmp/distensor-trainer-test /tmp/distensor-provider-test

   # If using local Docker
   make sandbox-cloud-down

Troubleshooting
---------------

**pip hash mismatch / 756-byte download**
   The wheel URL resolved to an HTML page instead of the binary.  Ensure
   the ``--extra-index-url`` ends with ``/install/simple/`` (trailing slash
   required) and that you are using ``https://`` for Railway.

**``ModuleNotFoundError: distensor.proto.auth_pb2``**
   The wheel was built without proto stubs.  Rebuild with ``make proto``
   before ``uv build --wheel``, and ensure ``pyproject.toml`` has
   ``ignore-vcs = true`` under ``[tool.hatch.build]``.

**Provider says "No API key configured"**
   Pass ``DISTENSOR_API_KEY=dt_p_...`` as an environment variable or run
   ``distensor-server setup`` to store a key in the system keychain.

**``SessionError: API key required for mode cloud``**
   Cloud mode requires an API key.  Pass any ``dt_u_`` prefixed string
   when auth is disabled on the hub.
