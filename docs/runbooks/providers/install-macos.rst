Install on macOS
=================

This guide walks through installing the disTensor node app on an Apple
Silicon Mac so your machine contributes compute to the network.

Requirements
------------

- macOS 13 (Ventura) or later
- Apple Silicon (M1, M2, M3, M4)
- A provider API key (starts with ``dt_p_``)

Install via curl-pipe
---------------------

Open the install page on the cloud API to get the exact command for
your deployment::

    http://<api-server>:8000/install/

The page shows the full curl-pipe command with the correct URL and
hub endpoint already filled in — just paste your API key and run it.

If you already know the API server address::

    DISTENSOR_API_KEY=dt_p_... curl -fsSL http://<api-server>:8000/install/macos.sh | bash

The installer derives the hub endpoint from the same server that
served the script — no hardcoded hostnames.

The installer:

1. Checks architecture (arm64) and macOS version (>= 13).
2. Installs ``uv`` if missing.
3. Creates an isolated venv at ``~/.distensor/venv``.
4. Installs ``distensor-server`` and ``distensor-tui``.
5. Unloads any pre-v1 LaunchAgent (``com.distensor.node``).
6. Prompts for the API key if not set via environment.
7. Writes a config file at ``~/.distensor/config.toml``.
8. Renders and loads a LaunchAgent plist so the server starts at login.
9. Prints instructions to run ``distensor``.

After install, run ``distensor`` to open the provider dashboard.

Install from the repo (development)
------------------------------------

::

    make install-node-app
    make node-server HUB_ENDPOINT=localhost:50051 API_KEY=dt_p_...

What Gets Installed
-------------------

Two Python packages and a LaunchAgent:

``distensor-server``
    The node supervisor. Runs a ``NodeDaemon`` in-process, serves a
    status endpoint on ``127.0.0.1:50054``, manages credentials via
    keychain, captures logs to ``~/.distensor/distensor-server.log``.

``distensor-tui``
    The terminal dashboard. Connects to the local status endpoint to
    show live node state — it never imports the training library
    directly.

``com.distensor.server.plist``
    A LaunchAgent at ``~/Library/LaunchAgents/`` that starts the
    server at login with ``KeepAlive=true``.

File Layout
-----------

::

    ~/.distensor/
    ├── venv/                    # Isolated Python environment
    ├── config.toml              # Hub endpoint, device, ports
    ├── credentials.json         # Fallback if keychain unavailable (chmod 600)
    ├── distensor-server.log     # Supervisor + node log output
    └── server.port              # Port file (read by the TUI)

    ~/Library/LaunchAgents/
    └── com.distensor.server.plist

Server Commands
---------------

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Command
     - Purpose
   * - ``distensor-server run``
     - Foreground run (what the LaunchAgent invokes)
   * - ``distensor-server start``
     - Load the LaunchAgent and return
   * - ``distensor-server stop``
     - Unload the LaunchAgent and return
   * - ``distensor-server restart``
     - Stop then start
   * - ``distensor-server status``
     - Print one-line status; exit code 0 = connected, 1 = disconnected, 2 = offline
   * - ``distensor-server setup``
     - Store provider API key (keychain or file fallback)
   * - ``distensor-server logs``
     - Print log file path; ``--tail N`` to show last N lines

Configuration
-------------

Settings resolve in this order (highest wins):

1. Command-line flags (``--hub``, ``--device``, ``--status-port``, ...)
2. Environment variables (``DISTENSOR_HUB_ENDPOINT``, ``DISTENSOR_API_KEY``, ...)
3. Config file at ``~/.distensor/config.toml``
4. Built-in defaults

Example ``config.toml``::

    [server]
    hub_endpoint = "your-server.example.com:50051"
    device = "auto"
    status_port = 50054
    log_file = "/Users/alice/.distensor/distensor-server.log"
    cloud_api_endpoint = "https://<your-api-server>"

Credentials
-----------

The provider API key is stored via the system keychain (macOS
Keychain). If no keychain backend is available, the key falls back
to ``~/.distensor/credentials.json`` (chmod 600) with a warning.

To rotate your key::

    distensor-server setup

The server re-reads credentials on every hub reconnect, so rotation
takes effect without a restart.

Updating
--------

Re-run the installer — it is idempotent::

    curl -fsSL https://<your-api-server>/install/macos.sh | bash

This pulls the latest wheels, reinstalls into the existing venv,
and reloads the LaunchAgent.

Uninstalling
------------

::

    curl -fsSL https://<your-api-server>/install/uninstall.sh | bash

Or manually::

    launchctl unload ~/Library/LaunchAgents/com.distensor.server.plist
    rm ~/Library/LaunchAgents/com.distensor.server.plist
    rm -rf ~/.distensor
    security delete-generic-password -s distensor-server 2>/dev/null || true

The uninstall script preserves the log file to ``/tmp/`` so you can
reference it when filing a support issue.

Troubleshooting
---------------

Server won't start
^^^^^^^^^^^^^^^^^^

Check logs::

    distensor-server logs --tail 50

Or read the file directly::

    cat ~/.distensor/distensor-server.log

Port conflict
^^^^^^^^^^^^^

If port 50054 is occupied, the server picks a free port and writes
it to ``~/.distensor/server.port``. The TUI reads this file
automatically.

TUI shows "server offline"
^^^^^^^^^^^^^^^^^^^^^^^^^^

- Check if the server is running: ``distensor-server status``
- Start it: ``distensor-server start``
- Check that ``~/.distensor/server.port`` exists and the port is reachable

MPS not detected
^^^^^^^^^^^^^^^^

MPS is the active training backend on Apple Silicon. The TUI dashboard
and sidebar show the resolved accelerator as ``Apple M4 Pro (MPS)`` (or
your chip) when it is working. If you see ``cpu`` instead:

- Ensure you are on Apple Silicon (``uname -m`` should print ``arm64``)
- Check torch: ``python -c "import torch; print(torch.backends.mps.is_available())"``
- Run the health screen in the TUI (press ``h``) for a full diagnostic

MLX is installed on Apple Silicon but **not** the active backend — it is
advertised as a capability for future MLX-aware workloads only. See
:doc:`ADR-0008 </architecture/decisions/0008-mlx-deferred-mps-primary>`
for the rationale. Verify MLX is merely present with
``python -c "import mlx.core"``; you should not expect the TUI to report
``backend=mlx``.
