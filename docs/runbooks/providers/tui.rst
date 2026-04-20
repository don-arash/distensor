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

Layout
------

The app runs a persistent sidebar on the left and swaps content panels
on the right via a ``ContentSwitcher``. The footer shows the active
keybindings for the current panel.

Global keybindings:

.. list-table::
   :widths: 12 50
   :header-rows: 1

   * - Key
     - Action
   * - ``d``
     - Switch to Dashboard panel
   * - ``h``
     - Switch to Health panel
   * - ``l``
     - Switch to Logs panel
   * - ``s``
     - Switch to Settings panel
   * - ``↑`` / ``↓``
     - Move focus to previous/next sidebar item (also switches panel)
   * - ``q``
     - Quit

Panels
------

Dashboard (default)
^^^^^^^^^^^^^^^^^^^

Landing panel. Composed of:

- **Header** — uptime and the resolved accelerator, e.g.
  ``uptime 0h04m · Apple M4 Pro (MPS) · heartbeat 1.2s ago``. The
  accelerator string reads ``gpu_type`` and ``backend`` from
  ``/status``; on NVIDIA workers it shows e.g. ``NVIDIA A100 (CUDA)``.
  MLX is never shown here — see
  :doc:`ADR-0008 </architecture/decisions/0008-mlx-deferred-mps-primary>`.
- **Metric cards** — GPU memory, CPU utilization, shard count.
- **Active Work table** — loaded shards per job (pipeline stage,
  DP/TP rank, layer count). Empty when no work is assigned.
- **Health strip** — compact summary of the latest ``/health`` checks.

The sidebar connection line also shows ``node_id · Apple M4 Pro (mps) ·
36 GB`` so the active accelerator stays visible from every panel.

Values come from ``/status``, ``/metrics``, and ``/health``, polled
every 0.5 seconds. Nothing is synthetic or mocked.

Health
^^^^^^

Environment sanity checks from the ``/health`` endpoint:

- Platform + architecture (Apple Silicon detected)
- Python version
- disTensor library version
- torch MPS availability (the active backend on Apple Silicon)
- MLX import check (availability only; MLX is not auto-selected —
  see :doc:`ADR-0008 </architecture/decisions/0008-mlx-deferred-mps-primary>`)
- Hub reachability
- Keychain backend present and writable

Each row reports ``ok`` / not-ok plus the underlying detail string
returned by the server.

Panel-specific key: ``r`` re-runs the checks immediately.

Logs
^^^^

Live tail of the supervisor's log file, pulled from ``/logs?tail=N``.

Panel-specific keys:

.. list-table::
   :widths: 10 50

   * - ``f``
     - Toggle follow mode (auto-scroll on/off)
   * - ``c``
     - Clear the displayed log lines

Settings
^^^^^^^^

Read-only display of current configuration (from ``/config`` plus
``/status``):

- Hub endpoint
- Cloud API endpoint
- Device selection
- Node ID
- Status port
- Log file path
- Config file path
- API key presence (never shows the secret)

Actions (rotate key, restart, quit) land in a future milestone.

First-Run Onboarding
---------------------

When ``distensor`` is launched and either ``~/.distensor/server.port``
does not exist or no credentials are stored, the onboarding modal
appears:

1. **Welcome** — explains what the TUI is about to do.
2. **API key input** — masked field. Validated against the cloud API.
3. **Connecting** — stores credentials via
   ``distensor-server setup --api-key STDIN``, starts the server via
   ``distensor-server start``, then polls the status endpoint until
   it responds.
4. **Dashboard** — the modal dismisses and the live dashboard appears.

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
