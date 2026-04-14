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

.. code-block:: bash

   # Hub endpoint: localhost:50051 for local Docker, or the Railway gRPC host
   DISTENSOR_API_KEY=dt_p_test \
     distensor-server run \
       --hub localhost:50051 \
       --device cpu \
       --node-id test-provider-1 \
       --status-port 50054

You should see::

   ✓ Registered successfully: test-provider-1 @ test-provider-1:50052
     Status: idle, ready for work

Verify the status endpoint:

.. code-block:: bash

   curl -s http://localhost:50054/status | python3 -m json.tool

Step 4 — Connect the trainer to the cloud
------------------------------------------

In the trainer venv (step 1), start Python and query the mesh:

.. code-block:: python

   import distensor as ds

   ds.reset()

   # For local Docker hub:
   import os
   os.environ["DISTENSOR_HUB_ENDPOINT"] = "localhost:50051"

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
