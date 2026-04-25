Install on Linux
================

This guide walks through installing the disTensor node app on a Linux
host so it contributes compute to the network. Two channels are
supported: a Docker container (recommended for headless servers) and a
native systemd install via curl-pipe.

Requirements
------------

- Linux x86_64 or aarch64
- Docker 20.10+ (for the container channel) **or** ``systemd`` with
  ``systemctl --user`` (for the native channel)
- A provider API key (starts with ``dt_p_``)
- Outbound reachability to the hub gRPC endpoint (default port
  ``50051``)

.. note::

   Only providers running on Linux or in a headless server environment
   should use this guide. macOS providers should use the native ``.pkg``
   installer (see :doc:`install-macos`); Docker Desktop on macOS does
   not pass through MPS.

Channel A — Docker (recommended)
--------------------------------

The provider node ships as a CPU-only image at
``ghcr.io/don-arash/distensor-provider:latest`` (CUDA and ROCm variants
are tracked in subsequent rollouts; until the image is published, build
locally with ``make docker-provider-build`` and run the resulting
``distensor-provider:local`` tag).

Pull and run with auto-restart::

    docker run -d --name distensor \
      --restart unless-stopped \
      -e DISTENSOR_HUB_ENDPOINT=<hub-host>:50051 \
      -e DISTENSOR_API_KEY=dt_p_... \
      -e DISTENSOR_HUB_CA_URL=https://<api-host>/install/hub-ca.pem \
      ghcr.io/don-arash/distensor-provider:latest

Open the TUI dashboard against the running container::

    docker exec -it distensor distensor

Required environment variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Variable
     - Purpose
   * - ``DISTENSOR_HUB_ENDPOINT``
     - ``host:port`` of the hub gRPC service. No default.
   * - ``DISTENSOR_API_KEY``
     - Provider API key. Must start with ``dt_p_``.

Optional environment variables of note: ``DISTENSOR_HUB_TLS``,
``DISTENSOR_HUB_TLS_CA``, ``DISTENSOR_HUB_CA_URL``, ``DISTENSOR_DEVICE``,
``DISTENSOR_NODE_ID``, ``DISTENSOR_ADVERTISE_HOST``,
``DISTENSOR_ADVERTISE_PORT``, ``DISTENSOR_ADVERTISE_P2P_PORT``,
``DISTENSOR_STATUS_PORT``. See ``distributions/docker/README.md`` for
the full table.

Ports
^^^^^

.. list-table::
   :widths: 15 50 35
   :header-rows: 1

   * - Port
     - Purpose
     - Expose to
   * - ``50052``
     - Compute gRPC (control)
     - hub
   * - ``50053``
     - P2P data plane
     - peer workers
   * - ``50054``
     - Local status HTTP
     - localhost / TUI only

Expose ``50052``/``50053`` (``-p 50052:50052 -p 50053:50053``) when the
provider is directly reachable from the hub and from peer workers.
Behind NAT, leave them closed and wait for the reverse-tunnel work
(tracked in #34).

Logs
^^^^

The container writes the supervisor + node log to stdout/stderr. View
with::

    docker logs -f distensor

The same log is also available inside the container at
``/root/.distensor/distensor-server.log``.

Channel B — systemd (native install)
------------------------------------

For bare-metal Linux providers without Docker, the cloud API serves a
curl-pipe installer that materializes a Python venv under
``~/.distensor`` and registers a ``systemctl --user`` unit::

    DISTENSOR_API_KEY=dt_p_... curl -fsSL https://<api-host>/install/linux.sh | bash

The installer:

1. Validates architecture (``x86_64`` or ``aarch64``) and that
   ``systemctl`` is present.
2. Creates ``~/.distensor/venv`` and installs ``distensor``,
   ``distensor-server``, and ``distensor-tui`` from PyPI.
3. Renders the systemd user unit at
   ``~/.config/systemd/user/distensor-server.service`` and an updater
   timer (``distensor-server-update.{service,timer}``).
4. Calls ``loginctl enable-linger`` so the service runs even when the
   provider is not logged in (set ``DISTENSOR_NO_LINGER=1`` to skip).
5. Writes ``~/.distensor/config.toml`` with the hub endpoint and API
   key.

Manage the service::

    systemctl --user start distensor-server
    systemctl --user status distensor-server
    journalctl --user -u distensor-server -f

The unit served at ``GET /install/service`` (and bundled by the
installer) is::

    [Unit]
    Description=disTensor compute provider node
    After=network-online.target
    Wants=network-online.target

    [Service]
    Type=simple
    ExecStart=__BIN__ run --config __CONFIG__
    Restart=on-failure
    RestartSec=10s
    StandardOutput=journal
    StandardError=journal
    OOMPolicy=kill

    [Install]
    WantedBy=default.target

The installer substitutes ``__BIN__`` (path to ``distensor-server``
inside the venv) and ``__CONFIG__`` (path to ``config.toml``).

Verifying registration
----------------------

After the node is running, confirm the cloud API recognizes the caller
and has linked the provider role::

    curl -fsS \
      -H "Authorization: Bearer dt_p_..." \
      https://<api-host>/auth/me

The ``MeResponse`` payload includes ``roles`` (should contain
``"provider"``), ``provider_id``, ``trust_score``, and ``payout_method``.

To list workers attached to your provider account::

    curl -fsS \
      -H "Authorization: Bearer dt_p_..." \
      https://<api-host>/workers

The response is a ``WorkerListResponse``; each worker carries
``node_id``, ``status``, ``trust_score``, ``capabilities``, and
``last_heartbeat``.

.. note::

   There is no ``/providers/me`` route today; ``/auth/me`` is the
   verified equivalent for both user and provider profile lookup. If
   the request returns ``404`` or ``roles`` is missing ``"provider"``,
   the API key was issued without the provider role — see
   ``/auth/add-provider-role``.

Troubleshooting
---------------

Service won't start
^^^^^^^^^^^^^^^^^^^

Inspect the journal::

    journalctl --user -u distensor-server -n 200 --no-pager

Or, for the Docker channel, inspect container logs::

    docker logs --tail 200 distensor

Hub unreachable
^^^^^^^^^^^^^^^

The supervisor logs ``hub connect failed`` when the gRPC endpoint
rejects the dial. Verify the endpoint is correct (``host:port``,
gRPC-h2c by default), reachable, and — if TLS is in front of the hub —
that ``DISTENSOR_HUB_TLS_CA`` or ``DISTENSOR_HUB_CA_URL`` is set.

Heartbeats stop showing up
^^^^^^^^^^^^^^^^^^^^^^^^^^

Heartbeats run on a 10-second interval (see
``distensor.node.config.NodeConfig.heartbeat_interval_seconds``). The
cloud-side Redis TTL on each heartbeat is 30 seconds
(``WorkerRegistryService(heartbeat_ttl=30)``). If the worker dropped
out, ``last_heartbeat`` in ``GET /workers/{node_id}`` will be older
than 30 seconds.
