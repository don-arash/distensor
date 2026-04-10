Provider Dashboard (TUI)
========================

The ``distensor`` command opens a full-screen terminal dashboard for
your compute node. It reads state from the local ``distensor-server``
status endpoint — it never imports the training library directly.

Launch::

    distensor

Or with options::

    distensor --host 127.0.0.1:50054   # Override status endpoint
    distensor --log-level DEBUG         # TUI debug logging

Screens
-------

Navigate between screens using the key shown in the footer.

Dashboard (default)
^^^^^^^^^^^^^^^^^^^

The landing screen. Shows:

- **Status bar** — connection dot (green/red), node ID, backend, uptime.
- **Active Work panel** — loaded shards by job, pipeline stage, DP/TP
  rank, and layer count. Shows "idle" when no work is assigned.
- **Metrics panel** — GPU memory usage, CPU utilization, heartbeat age.
- **Session stats** — shard count, last loss, last gradient norm.

All values come from ``/status`` and ``/metrics`` endpoints, polled
every 0.5 seconds. Nothing is synthetic or mocked.

Keybindings:

.. list-table::
   :widths: 10 50

   * - ``h``
     - Switch to Health screen
   * - ``l``
     - Switch to Logs screen
   * - ``s``
     - Switch to Settings screen
   * - ``q``
     - Quit

Health
^^^^^^

Environment sanity checks from the ``/health`` endpoint:

- Platform + architecture (Apple Silicon detected)
- Python version
- disTensor library version
- torch MPS availability
- MLX import check
- Hub reachability (TCP connect + protocol version)
- Keychain backend present and writable

Each row shows green **✓** or red **✗** with the underlying detail.

Keybindings:

.. list-table::
   :widths: 10 50

   * - ``r``
     - Re-run all checks
   * - ``d``
     - Back to Dashboard

Logs
^^^^

Live tail of the supervisor's log file, pulled from ``/logs?tail=N``.

Keybindings:

.. list-table::
   :widths: 10 50

   * - ``f``
     - Toggle follow mode (auto-scroll on/off)
   * - ``c``
     - Clear the displayed log lines
   * - ``d``
     - Back to Dashboard

Settings
^^^^^^^^

Read-only display of current configuration:

- API key presence (masked — never shows the secret)
- Hub endpoint
- Cloud API endpoint
- Device selection
- Node ID
- Status port
- Log file path
- Config file path

Actions (rotate key, restart, quit) land in a future milestone.

First-Run Onboarding
---------------------

When ``distensor`` is launched and either ``~/.distensor/server.port``
does not exist or no credentials are stored, the onboarding modal
appears:

1. **Welcome** — explains what the TUI is about to do.
2. **API key input** — masked field. Validates against the cloud API
   (``GET /auth/me``).
3. **Store credential** — calls ``distensor-server setup --api-key STDIN``.
4. **Start the server** — shells out to ``distensor-server start``.
5. **Wait** — polls the status endpoint for up to 15 seconds.
6. **Dashboard** — the modal dismisses and the live dashboard appears.

Subsequent launches skip onboarding and go straight to the Dashboard.

Server Offline Banner
---------------------

If the status endpoint is unreachable (port file missing, connection
refused), every screen shows a "server offline" banner with
zero/placeholder values. The TUI retries every 2 seconds.

To fix:

- ``distensor-server start`` to load the LaunchAgent
- ``distensor-server status`` to check the server state
- ``distensor-server logs --tail 20`` to see what went wrong

Data Source
-----------

The TUI holds a ``StatusClient`` targeting ``127.0.0.1:<port>`` where
the port is read from ``~/.distensor/server.port`` at startup and
re-read if the file changes. This means the TUI survives server
restarts without needing a TUI restart.

Status Endpoint Reference
--------------------------

The TUI reads these endpoints (all ``GET``, all return JSON):

.. list-table::
   :widths: 20 50
   :header-rows: 1

   * - Path
     - Content
   * - ``/status``
     - Supervisor version/uptime, node ID/connection/backend, active shards, loss
   * - ``/metrics``
     - Memory allocated/total/utilization, CPU utilization, heartbeat age
   * - ``/health``
     - Array of environment checks (name, ok, detail)
   * - ``/logs?tail=N``
     - Last N log lines (max 2000), file path, size, rotation timestamp
   * - ``/config``
     - Hub endpoint, device, log file, config file, status port, node ID
