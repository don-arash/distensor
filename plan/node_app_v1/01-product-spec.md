# disTensor Node App — Product Spec (v1)

## One-paragraph summary

The disTensor Node App is the product that providers install on their
own machines to contribute compute to the disTensor network. It is a
cross-platform, self-supervising node runtime with a terminal UI on top,
packaged per platform (macOS first; Linux and Windows later). It runs
**the exact same `distensor.node` code** that sandbox workers already
run today — loads shards, executes forward/backward, participates in
P2P sync — but with a real lifecycle (start/restart/crash recovery),
credential storage, local status introspection, and a full-screen TUI
that the provider uses as their day-to-day interface to the machine.

This spec covers the product shape, the repo layout, the three
components that make it up, how they talk to each other, the install
and update flows, and a milestone plan. Mac is in scope for v1;
Linux and Windows are explicitly out of scope for the initial
implementation but the architecture is designed so adding them is a
sibling directory, not a rewrite.

---

## Goals

1. **One command installs a fully working compute node** on a provider's
   Mac. After install, the machine is discoverable in the cloud
   console, accepting work, and survives reboots without manual
   intervention.

2. **A real UI on top of a real node.** The provider can type `distensor`
   in a terminal and see a live dashboard of *their actual node* —
   current job, live GPU/memory metrics, hub connection state, logs,
   health checks — all sourced from the running process, not a mock.

3. **Runs what sandbox nodes run.** The compute path is `distensor.node`,
   unchanged. The product adds a supervisor around it, not a parallel
   implementation. Bug fixes in the training backend automatically
   reach providers via the standard release cycle.

4. **Cross-platform by construction.** The TUI and server components
   are platform-agnostic Python. Only the installer, service manager
   integration, and distribution artifacts are per-platform. Adding
   Linux or Windows in a later milestone is additive, not structural.

5. **Clean separation from the library.** The product lives under
   `packages/distributions/` at the repo root. The `distensor/` Python
   package stays focused on being the training backend. Application
   and packaging concerns do not leak into the library.

## Non-goals

- **Not a native GUI in v1.** No SwiftUI app, no Dock icon, no menu
  bar. The TUI is the interface. A thin SwiftUI wrapper can be added
  as M6+ without changing the server or TUI.
- **Not a trainer onboarding surface.** Trainers install via the
  existing `pip install distensor` path (trainer SDK). The app is for
  providers.
- **Not a replacement for the web console.** The web console is the
  fleet-management view across many providers and runs. The TUI is
  the single-machine view for the provider who owns that machine.
- **Not a custom torch build.** Torch with MPS and MLX coexist via
  the existing `distensor.node.compute.mlx_backend` bridge. No fork.
- **Not a bundled Python runtime in v1.** The installer uses `uv`
  to create a venv and pip-install the package. Fully self-contained
  `.app`/`.pkg` with an embedded Python interpreter is M5+.

## Audience & deployment targets

The primary audience is technical providers — ML/engineering
hobbyists, indie researchers, and small teams — who already have
terminals open and are comfortable with `curl | bash` installs but
want a product experience, not a set of scripts.

| Platform | Hardware | v1 | Later |
|---|---|---|---|
| macOS 13+ | Apple Silicon (M1–M4) | ✅ | — |
| Linux | NVIDIA (CUDA) | ❌ | M6 |
| Linux | AMD (ROCm) | ❌ | M7 |
| Windows 11 | NVIDIA (CUDA via WSL2) | ❌ | M8 |
| macOS 13+ | Intel | ❌ | Never (deprecated) |

Windows/Linux providers can already run the sandbox worker Docker
image today. The app gives them a better experience, but they are not
blocked on v1 to participate.

---

## Architecture

Three components, one process on the provider's machine.

```
┌──────────────────────────────────────────────────────────────┐
│ Provider's Mac                                               │
│                                                              │
│  ┌────────────────┐   HTTP    ┌─────────────────────────┐    │
│  │ distensor      │ ────────▶ │ distensor-server         │    │
│  │   (TUI, tty)   │ 127.0.0.1 │                          │    │
│  └────────────────┘   :50054  │ ┌──────────────────────┐ │    │
│         ▲                     │ │ Status HTTP server   │ │    │
│         │                     │ └──────────────────────┘ │    │
│         │                     │ ┌──────────────────────┐ │    │
│         │                     │ │ distensor.node.Node  │ │    │
│         │                     │ │ (in-process)          │ │    │
│         │                     │ └──────────┬───────────┘ │    │
│         │                     └────────────┼─────────────┘    │
│         │                                  │                  │
│         │                                  ▼ gRPC              │
│         │                     ┌─────────────────────────┐     │
│         │                     │ disTensor cloud hub     │     │
│         │                     └─────────────────────────┘     │
│         │                                                     │
│  ┌──────┴──────┐                                              │
│  │ Keychain    │                                              │
│  │ (API key)   │                                              │
│  └─────────────┘                                              │
└──────────────────────────────────────────────────────────────┘
```

**`distensor-server`** is the supervisor. It owns the lifecycle of
one local node: constructs a `distensor.node.Node` in-process, runs
it, runs a tiny HTTP status server alongside it on TCP loopback,
reads and writes credentials via `keyring`, captures the daemon's log
output to a file, and handles graceful shutdown on SIGINT/SIGTERM. It
is auto-started at login via macOS LaunchAgent (or systemd-user on
Linux, later).

**`distensor`** (the TUI) is the provider's front door. It reads the
server's status endpoint, renders a full-screen Textual dashboard,
and does *not* import `distensor.node` directly. This is load-bearing:
the TUI is pure UI, the server is where the compute lives. Swapping
TUI implementations (a future Swift menu-bar app, a web UI, a CLI
report command) never touches the compute path.

**Keychain / credential store** holds the provider API key. Only the
server reads it (for hub auth); the TUI shows presence/absence, never
the secret itself.

### Why in-process (server + Node)

The alternative is subprocess: server spawns `python -m distensor.node`
and talks to it over the same status endpoint. We are choosing
in-process for v1 because:

1. The status endpoint can directly read Python state (`node.shards`,
   `compute_service.get_last_loss()`, backend memory, heartbeat
   timestamps) without any IPC marshalling.
2. The sandbox already runs Node in-process inside its Docker workers
   — we mirror that shape exactly.
3. One process is simpler to install, sign, supervise, and crash-report.
4. If crash isolation becomes a real problem (one bad shard takes down
   the supervisor), we switch to subprocess in M6+. The status endpoint
   contract stays identical, so the TUI is unaffected.

### Why the TUI never imports the node

Putting a hard wall between TUI and compute means:

- A future native Mac `.app` wrapper (Swift + menu-bar) can re-implement
  just the UI half without duplicating any compute logic.
- The same TUI works for Linux and Windows providers once the server
  is ported — no conditional imports.
- TUI crashes don't affect the node; node crashes are visible to the
  TUI as "server unreachable" state, not hard failures.
- We can write a `distensor status --json` CLI that serves the same
  data to scripts, by hitting the same endpoint.

---

## Repo layout

```
distensor/                          # Existing library (unchanged)
  node/
  hub/
  training/
  ...

packages/                           # NEW — distribution & packaging
└── distributions/
    ├── server/                     # Cross-platform supervisor
    │   ├── pyproject.toml
    │   ├── README.md
    │   └── src/distensor_server/
    │       ├── __init__.py
    │       ├── __main__.py         # `distensor-server` entry point
    │       ├── supervisor.py       # Lifecycle, signal handling
    │       ├── status_server.py    # HTTP status endpoint
    │       ├── credentials.py      # keyring + file fallback
    │       ├── config.py           # Config resolution
    │       └── log_capture.py      # stdout/stderr → log file
    │
    ├── tui/                        # Cross-platform Textual UI
    │   ├── pyproject.toml
    │   ├── README.md
    │   └── src/distensor_tui/
    │       ├── __init__.py
    │       ├── __main__.py         # `distensor` entry point
    │       ├── app.py              # ProviderApp (Textual)
    │       ├── client.py           # HTTP client for status endpoint
    │       ├── screens/
    │       │   ├── dashboard.py
    │       │   ├── health.py
    │       │   ├── logs.py
    │       │   ├── settings.py
    │       │   └── onboarding.py
    │       └── styles.tcss
    │
    └── macos/                      # Mac-specific distribution
        ├── README.md
        ├── install.sh.tmpl          # Curl-pipe installer template
        ├── com.distensor.server.plist  # LaunchAgent
        ├── build-pkg.sh             # .pkg build pipeline (paused)
        ├── uninstall.sh
        └── notarize.sh              # Signing/notarization (paused)
```

**Things that move or get renamed:**

- `packaging/macos/` → `packages/distributions/macos/`. The existing
  directory holds `install.sh`, `build-pkg.sh`, `README.md`, and
  `com.distensor.node.plist`. Contents move verbatim except the plist,
  which is renamed to `com.distensor.server.plist` to match the new
  binary name. The old label (`com.distensor.node`) stops being used;
  any provider who installed a pre-v1 prototype needs to unload the
  old LaunchAgent during the v1 install — the installer handles this
  by running `launchctl unload ~/Library/LaunchAgents/com.distensor.node.plist 2>/dev/null`
  before loading the new one.

**Things that get added (not renamed from an existing file):**

- A new cloud API router under `distensor/cloud/api/routers/install.py`
  that serves the rendered bash installer and hosts the PEP 503 index
  for the three wheels. This router does not exist today and is a
  fresh addition in M1c.
- The bash installer template at
  `packages/distributions/macos/install.sh.tmpl`, which the new router
  reads at request time. (The current `packaging/macos/install.sh` is
  a static script, not a template; the templated form is new.)

**What stays where it is:**

- `distensor/node/` — unchanged. The server imports `NodeDaemon` and
  friends from it directly.
- Everything under `distensor/` other than new imports from the
  supervisor. No library code moves.

---

## Component: server

### Responsibilities

1. Run one `distensor.node.Node` in-process against a configured hub.
2. Survive transient hub disconnects (reuse the existing `NodeDaemon`
   reconnect loop; do not reimplement).
3. Serve a read-only HTTP status endpoint on `127.0.0.1` that the TUI
   reads.
4. Capture the node's stdout+stderr to a rolling log file.
5. Read the provider API key from keychain / env / config file
   (precedence order).
6. Handle SIGINT / SIGTERM with a clean shutdown that unregisters from
   the hub before exiting.
7. Expose a handful of `distensor-server` subcommands for lifecycle
   management from scripts and the installer.

### Entry point and CLI

Installed as a console script named `distensor-server` via
`packages/distributions/server/pyproject.toml`.

```
distensor-server run       # Foreground run (used by LaunchAgent)
distensor-server start     # Load the LaunchAgent; return
distensor-server stop      # Unload the LaunchAgent; return
distensor-server restart   # Stop then start
distensor-server status    # Print one-line status, exit code = state
distensor-server setup     # Interactive credential setup (used by installer)
distensor-server logs      # Print path to the log file, optionally tail
```

`run` is the long-running form and what the LaunchAgent invokes. The
others are thin wrappers around `launchctl` (mac) or `systemctl --user`
(linux, later). On Windows (much later) these use the Windows Service
API.

### Configuration precedence

Settings resolve in this order, highest first:

1. Command-line flags (`--hub`, `--device`, `--port`, ...)
2. Environment variables (`DISTENSOR_HUB_ENDPOINT`, `DISTENSOR_API_KEY`, ...)
3. Config file at `~/.distensor/config.toml`
4. Built-in defaults

The installer writes the config file once at install time, so
subsequent runs don't need any flags or env vars.

### In-process Node lifecycle

```python
def run() -> int:
    config = load_config()
    creds = load_credentials()
    node_cfg = NodeConfig(
        hub_endpoint=config.hub_endpoint,
        api_key=creds.api_key if creds else None,
        device=config.device,
        node_id=config.node_id,
        ...
    )
    daemon = NodeDaemon(node_cfg)
    supervisor = Supervisor(
        daemon=daemon,
        status_server=StatusServer(daemon, port=config.status_port),
        log_file=config.log_file,
    )
    return supervisor.run()
```

The `Supervisor` class owns three long-lived pieces:

- The `NodeDaemon` (existing, unchanged) running the Node.
- A `StatusServer` thread serving the local HTTP endpoint.
- Signal handlers for SIGINT/SIGTERM that trigger clean shutdown.

The supervisor is also responsible for updating state that the status
endpoint reports but that the Node itself doesn't track today:

- `supervisor_started_at` — unix timestamp of when the server process
  started (distinct from `node.started_at` which tracks the current
  reconnect attempt).
- `reconnect_count` — already on `NodeDaemon`, just exposed.
- `last_error` — the most recent exception the daemon's reconnect loop
  caught, if any.

### Status HTTP endpoint

Stdlib `http.server.ThreadingHTTPServer`, bound to `127.0.0.1` on a
fixed port (default 50054, overridable via config). The supervisor
writes the chosen port to `~/.distensor/server.port` so the TUI can
discover it without a hardcoded value.

**Port file lifecycle:**
- Written immediately after a successful `bind()`, before
  `serve_forever()` starts accepting connections. A reader that sees
  the file can assume the listener is ready.
- Contains only the decimal port number, no newline. `chmod 0600`.
- Unlinked on clean shutdown via `atexit` plus the SIGINT/SIGTERM
  handlers.
- On supervisor crash, the file is not unlinked and may contain a
  stale port. Readers (the TUI) must treat `ECONNREFUSED` on the
  advertised port as "supervisor is down," not as an error. This is
  already the TUI's behavior for the "server offline" banner.
- If two supervisors attempt to start on the same host, the second
  one finds port 50054 occupied, picks a free port (see open
  question 4), and overwrites `server.port`. This silently splits
  the TUI across the two supervisors; single-host multi-node is an
  explicit non-goal in v1 (see open question 5).

**Port conflict:** if the default port is occupied and no override
is configured, the supervisor logs a warning, binds a free port, and
writes it to `server.port`. This keeps install-then-install-again
flows working without manual intervention; if the behavior confuses
people we fail-loud in a later milestone.

No auth. The bind is loopback-only and the file permissions on
`~/.distensor/server.port` are 0600 — any process running as the same
user can read the server's state, which is the correct security
boundary for a single-user machine. No remote reads, ever.

Routes (see "Status endpoint contract" below for full schemas):

| Method | Path | Purpose |
|---|---|---|
| GET | `/status` | Overall state: connected, node_id, backend, uptime, current shards |
| GET | `/metrics` | Live gauges: memory, cpu, heartbeat age |
| GET | `/health` | Environment checks: torch/mps, mlx, hub reachable, versions |
| GET | `/logs?tail=N` | Last N log lines (for the TUI's Logs screen) |
| GET | `/config` | Non-secret config (hub endpoint, device, log file path, etc.) |

### Credentials

`keyring` with service name `distensor-server`, username the hub
endpoint URL, password the provider API key.

File fallback: `~/.distensor/credentials.json`, chmod 600. Used when
no keyring backend is available (headless Linux without
gnome-keyring, some CI environments). Writing to the file backend is
logged as a warning so the user knows credentials aren't in the
system keychain.

The server reads credentials at startup and on every reconnect
attempt — rotating the key via `distensor-server setup` takes effect
without restart.

### Log capture

Node's stdout and stderr are redirected to
`~/.distensor/distensor-server.log`. M1a ships with plain append
(no rotation); M2 adds size-based rotation (10MB max, 3 rotated
files kept).

This is the file the TUI Logs screen tails, via the status
endpoint's `/logs?tail=N` route rather than by reading the file
directly. Reading through the server means the TUI never needs to
know the log path, which makes it portable across platforms.

**Rotation and the `/logs` endpoint:** `/logs?tail=N` returns the
last N lines from the current file only. After a rotation, any
lines that now live in `.1` or `.2` are not returned; the TUI will
simply see the current file's head as its tail until N more lines
accumulate. The response includes `rotated_at` (unix timestamp of
the most recent rotation, or `null`) so the TUI Logs screen can
render a thin separator marker when it notices a rotation has
happened between polls. Stitching across rotated files is not
planned — the gap marker is sufficient and the log file path is in
`/config` for anyone who wants the full history.

---

## Component: TUI

### Responsibilities

1. Render a full-screen Textual UI with four screens: Dashboard,
   Health, Logs, Settings.
2. Poll the server's status endpoint twice a second for the Dashboard.
3. Run a first-run onboarding flow when no credentials are stored.
4. Handle server-unreachable states gracefully (show "server offline"
   banner, don't crash, keep trying).
5. Never import `distensor.node` directly. All state comes from the
   status endpoint.

### Entry point and CLI

Installed as a console script named `distensor` via
`packages/distributions/tui/pyproject.toml`.

```
distensor                    # Launch the TUI
distensor --host URL         # Override status endpoint host (default loopback)
distensor --log-level LEVEL  # TUI's own log level (for debugging the TUI itself)
```

No subcommands in v1. Future: `distensor status` (one-shot JSON),
`distensor logs --follow` (non-TUI log tail for scripting).

The choice of `distensor` (no suffix) as the binary name is
deliberate: the "disTensor app" is the thing providers run. For
sandbox and CI use, `distensor.node` and `distensor-node-daemon` stay
exactly where they are with exactly their current names.

### Screens

**Dashboard** — the default landing screen.

Top: status bar with a connection dot, node id, backend, and uptime.

Middle: two panels side by side.
  - Left: "Active work" panel listing loaded shards by job id, stage,
    pipeline position. When the worker is idle, shows "idle".
  - Right: four metric tiles (GPU memory, CPU, network, heartbeat age).

Bottom: session stats (shards loaded, last loss, last grad norm). All
values come from the server's `/status` and `/metrics` endpoints —
there is nothing synthetic, nothing mocked.

**Health** — environment sanity checks.

Runs through the `/health` endpoint's reported checks:
- Platform + architecture
- Python version
- disTensor version (supervisor vs library)
- torch MPS available
- `import mlx.core` succeeds
- Hub reachable (TCP connect + protocol version exchange)
- Keychain backend present and writable

Each row renders green ✓ / red ✗ with the underlying detail. `r`
re-runs the checks. This is the screen providers hit when something
isn't working; it must be blunt and honest.

**Logs** — live tail of the supervisor's log file.

Pulls from `/logs?tail=N` and polls for new lines. `f` toggles
follow mode, `/` searches, `c` clears the view.

**Settings** — read-only values in v1, actions in M3.

- API key presence (masked)
- Hub endpoint
- Device selection (auto / mlx / mps / cpu)
- Supervisor log file path
- Node ID
- Config file path
- Data source (always "local server" in v1)

v1 shows values only. M3 adds:
- Rotate API key (calls `distensor-server setup`)
- Restart server (calls `distensor-server restart`)
- Quit server and disable LaunchAgent

**Onboarding modal** — shown on first run only.

Sequence (full detail in "First-run onboarding flow" below):
1. Welcome panel explaining what the TUI is about to do.
2. Masked API key input, validated against the cloud API.
3. Health check grid (same checks as the Health screen).
4. Confirm start → triggers `distensor-server start` via shell out.
5. Wait for the supervisor to come up (poll the status endpoint).
6. Drop into the Dashboard.

### Data source

The TUI holds a single `StatusClient` that targets `127.0.0.1:<port>`
where `<port>` is read from `~/.distensor/server.port` at startup
(and re-read if the file changes, so the TUI survives server
restarts without requiring a TUI restart).

When the server is unreachable (port file missing, connection
refused), the TUI renders a "server offline" banner at the top of
every screen and shows zeros/placeholders. It keeps retrying every
2s. No fallback to mock data.

---

## Component: macOS distribution

### Installer (curl-pipe, v1 default)

The cloud API serves a rendered bash script at
`GET /install/macos.sh`. Source of truth is
`packages/distributions/macos/install.sh.tmpl`, read by the cloud
install router and rendered per-request with the calling host's base
URL baked in as the default package index.

Flow:

1. Check arch (`uname -m` = arm64), OS (`uname -s` = Darwin), macOS
   version (>= 13).
2. Install `uv` if missing.
3. Create an isolated venv at `~/.distensor/venv`.
4. `uv pip install distensor-server distensor-tui` from the
   self-hosted PEP 503 index (see "Python packaging strategy").
5. Run the MPS + MLX health probe via
   `~/.distensor/venv/bin/distensor-server doctor`. Abort on failure.
6. Prompt for the API key if not set via env. Store via
   `distensor-server setup`.
7. Render the LaunchAgent plist at
   `~/Library/LaunchAgents/com.distensor.server.plist`, pointing at
   `~/.distensor/venv/bin/distensor-server run`.
8. `launchctl load` the plist. The supervisor comes up and registers
   with the hub.
9. Print a one-liner: "Run `distensor` to open your dashboard." and
   exit.

### LaunchAgent

`packages/distributions/macos/com.distensor.server.plist` is the
template. The installer substitutes:
- `__BIN__` → full path to `distensor-server`
- `__CONFIG__` → full path to the config file
- `__LOG__` → full path to the log file

The plist runs under the user's account (not root), with
`RunAtLoad=true`, `KeepAlive=true`, and
`ThrottleInterval=10`. Logs go to the same file the supervisor's own
log capture writes to, so both the plist and the supervisor converge
on one file.

### Uninstall

`packages/distributions/macos/uninstall.sh`:

```bash
launchctl unload ~/Library/LaunchAgents/com.distensor.server.plist
rm ~/Library/LaunchAgents/com.distensor.server.plist
rm -rf ~/.distensor
security delete-generic-password -s distensor-server 2>/dev/null || true
```

The TUI's Settings screen has a "Uninstall" action in M4 that runs
this script.

### .pkg build (paused until M5)

`build-pkg.sh` produces a signed, notarized `.pkg` that:
- Drops `install.sh` and the plist template under
  `/usr/local/share/distensor/`
- Runs `install.sh` in the postinstall as the invoking GUI user
- Can be distributed outside the curl-pipe flow for users who prefer
  a double-click install

Paused in v1. The curl-pipe flow is the supported path. Resuming
requires a Developer ID certificate and notarization credentials,
which are not set up yet.

### Updates (v1)

"Re-run the installer." The curl-pipe command is idempotent: running
it a second time pulls the latest wheel, reinstalls into the existing
venv, and reloads the LaunchAgent. The TUI's Settings screen shows
the running version vs. the latest version published to the cloud
index, with a "Update now" button that shells out to the installer.

True auto-update via Sparkle is M6+.

---

## Status endpoint contract

All endpoints return JSON. The contract is frozen once M1 ships and
additive-only afterward (new fields, never removed or renamed).

### `GET /status`

```json
{
  "supervisor": {
    "version": "0.2.0",
    "started_at": 1712000000.0,
    "uptime_seconds": 3600.0,
    "reconnect_count": 2,
    "last_error": null
  },
  "node": {
    "node_id": "m3-max-a7f3",
    "connected": true,
    "hub_endpoint": "api.distensor.example:50051",
    "backend": "mlx",
    "device": "mps:0",
    "api_key_set": true
  },
  "work": {
    "shards": [
      {
        "job_id": "run_7f3a921",
        "stage_id": 2,
        "pp_stage": 2,
        "dp_rank": 0,
        "tp_rank": 0,
        "layer_count": 6,
        "is_first_stage": false,
        "is_last_stage": false
      }
    ],
    "last_loss": 1.8234,
    "last_grad_norm_max": 0.94
  }
}
```

### `GET /metrics`

```json
{
  "memory": {
    "allocated_bytes": 12884901888,
    "total_bytes": 51539607552,
    "utilization": 0.25
  },
  "cpu": {
    "utilization": 0.12
  },
  "heartbeat": {
    "last_at": 1712003600.0,
    "age_seconds": 1.2,
    "last_ok": true,
    "last_error": ""
  }
}
```

GPU utilization is intentionally absent — the node already reports
0.0 in the protobuf metrics for this reason. The dashboard shows
memory-only gauges until a portable GPU-util source exists.

### `GET /health`

```json
{
  "checks": [
    {"name": "platform",       "ok": true,  "detail": "Darwin 24.0 (arm64) — Apple Silicon"},
    {"name": "python",         "ok": true,  "detail": "3.11.9"},
    {"name": "distensor",      "ok": true,  "detail": "0.2.0"},
    {"name": "torch_mps",      "ok": true,  "detail": "torch 2.6.0  mps=available"},
    {"name": "mlx",            "ok": true,  "detail": "mlx.core 0.16.2"},
    {"name": "hub_reachable",  "ok": true,  "detail": "api.distensor.example:50051  protocol=1.0"},
    {"name": "keychain",       "ok": true,  "detail": "macOS Keychain (rw)"}
  ]
}
```

### `GET /logs?tail=N`

```json
{
  "path": "/Users/alice/.distensor/distensor-server.log",
  "size_bytes": 1048576,
  "rotated_at": null,
  "lines": [
    "2026-04-09 12:00:00 [INFO] distensor.node: Registered with hub",
    "2026-04-09 12:00:05 [INFO] distensor.node: Heartbeat ok",
    "..."
  ]
}
```

`tail` defaults to 200, max 2000. `rotated_at` is the unix timestamp
of the most recent rotation if one has happened this process
lifetime, else `null`; the TUI uses it to render a gap marker when
rotation happens between polls.

### `GET /config`

```json
{
  "hub_endpoint": "api.distensor.example:50051",
  "cloud_api_endpoint": "https://api.distensor.example",
  "device": "auto",
  "log_file": "/Users/alice/.distensor/distensor-server.log",
  "config_file": "/Users/alice/.distensor/config.toml",
  "status_port": 50054,
  "node_id": "m3-max-a7f3"
}
```

### `POST /cloud/proxy` (reserved, stub in M1a)

Forwards a request to the configured cloud API, attaching the
provider API key from the credential store so the secret never
leaves the supervisor process. Request body:

```json
{
  "method": "GET",
  "path": "/v1/provider/earnings?range=30d",
  "body": null
}
```

Response body mirrors the upstream response:

```json
{
  "status": 200,
  "headers": {"content-type": "application/json"},
  "body": "{\"total_usd\": 12.34, ...}"
}
```

In M1a this route returns `501 Not Implemented` with
`{"error": "cloud_proxy_not_enabled"}`. The route is reserved in the
frozen contract so adding real proxying in M3 is additive, not a
breaking change. The TUI does not invoke it until M3.

This design resolves the "how does the TUI reach the cloud API"
question: the TUI never holds the provider API key; it asks the
supervisor to proxy instead. See "Cloud API proxy" below for the
rationale.

---

## Cloud API proxy

The TUI needs to hit the cloud API for the earnings and
jobs-history screens that land in M3. Two options were considered:

1. **TUI stores its own copy of the API key.** Simplest in code, but
   the secret now lives in two places (keychain + the TUI's memory
   per session) and the TUI has to re-prompt on rotation.
2. **TUI asks the server to read the key and return it on loopback.**
   Rejected. A loopback endpoint that hands out secrets is an
   attractive target for any local process running as the same user,
   and the read-only status endpoint's security model deliberately
   has no auth because it doesn't expose secrets. Adding one secret
   endpoint breaks that invariant.
3. **TUI asks the server to proxy the request.** The server holds
   the credential, signs the outbound HTTP request, and returns the
   response body to the TUI. The TUI never sees the key.

We're going with option 3. `POST /cloud/proxy` (see above) is the
contract. The supervisor allow-lists paths it will forward
(`/v1/provider/*` only) and rejects anything outside that prefix, so
a compromised TUI can't use the proxy to probe arbitrary cloud API
endpoints.

M1a reserves the route as a stub. M3 implements forwarding and adds
the TUI screens that use it.

---

## First-run onboarding flow

Triggered when `distensor` is run and either:
- `~/.distensor/server.port` does not exist (supervisor was never
  started), or
- No credentials are present in the keychain.

Sequence:

1. **Welcome modal.** Centered Textual modal. "Welcome to disTensor.
   Let's get your node on the network." Two buttons: "Continue" and
   "Quit".

2. **Credential input.** Masked text input. Label: "Paste your
   provider API key (starts with dt_p_)." Pressing Enter submits.

3. **Cloud validation.** Spinner while the TUI hits
   `GET <cloud-api>/auth/me` with the pasted key in the
   `X-API-Key` header. This endpoint does not exist in the cloud
   API today and is added in M1c — it returns the provider's
   account id and role if the key is valid, 401 otherwise. The
   cloud API base URL is read from the config file if present (set
   at install time), otherwise prompted for separately. On 401/403,
   show an inline error and return to the credential input.

   This is the only time the TUI sees the raw API key: the user
   just typed it, and it only lives in process memory until step 4
   hands it off to the server. After onboarding, all cloud API
   calls go through `POST /cloud/proxy` and the TUI holds nothing.

4. **Store credential.** Call `distensor-server setup --api-key STDIN`
   which writes to the keychain via `keyring`. Show ✓ on success.

5. **Environment health.** Run the same check grid the Health screen
   shows, inline in the modal. Must have torch+MPS and mlx green to
   continue.

6. **Start the supervisor.** Shell out to `distensor-server start`.
   Show a spinner until the status endpoint responds (`GET /status`
   returns 200), or time out at 15s with an inline error and a "Open
   logs" button.

7. **Transition to Dashboard.** Dismiss the modal; reveal the live
   Dashboard already populated from the status endpoint.

Subsequent runs skip all of this: if `~/.distensor/server.port` exists
and is reachable, the TUI opens straight to the Dashboard. If the
credential is missing but the supervisor is up, the TUI shows a
yellow banner "API key missing" and links to `distensor-server setup`.

---

## Python packaging strategy

**Two distinct distributions published alongside the main `distensor`
package:**

- `distensor-server` — contents of `packages/distributions/server/`.
  Depends on `distensor[worker-mlx]` on Mac (and `[worker-cuda]` /
  `[worker]` on other platforms), plus `keyring`.
- `distensor-tui` — contents of `packages/distributions/tui/`.
  Depends on `textual`, `httpx`. Does *not* depend on `distensor`.

Each has its own `pyproject.toml` under its directory. The monorepo
root gets a `[tool.hatch.envs]` or uv workspace config so
`uv pip install -e packages/distributions/server` and
`uv pip install -e packages/distributions/tui` work for development.

Reasons for three distributions instead of one:

1. **Layering is enforced by the package boundary.** `distensor-tui`
   cannot accidentally import `distensor.node` because it doesn't
   depend on `distensor`. A future Linux or Windows TUI build won't
   pull in Mac-specific deps.
2. **Users install what they need.** A CI job that wants to run a
   headless node gets `distensor-server` and skips the TUI entirely.
3. **Release independence.** The TUI and server can evolve at
   different speeds — a cosmetic TUI fix doesn't re-release the
   server binary.

The main `distensor` package is unchanged and remains the training
backend. Providers who install via the curl-pipe flow get all three:
the library (transitive), the server, and the TUI.

The cloud API's PEP 503 index is introduced in M1c under
`/install/simple/`, serving all three wheels from the same Railway
volume: `/install/simple/distensor/`,
`/install/simple/distensor-server/`, and
`/install/simple/distensor-tui/`. No such index exists today.

### Packaging layering: what the TUI duplicates

The TUI not depending on `distensor` is load-bearing: it lets the
TUI ship without pulling in torch, MLX, or any compute dependency,
and keeps the layer boundary enforced by the resolver rather than
by convention. The cost is that a few small helpers have to be
duplicated or re-derived:

- **Version string.** The TUI has its own `__version__` in
  `packages/distributions/tui/src/distensor_tui/__init__.py`,
  kept in lockstep with the main library via the release process
  (see open question 6 — locked versioning in v1).
- **XDG-style paths.** Both the server and the TUI compute
  `~/.distensor/` independently. This is ~5 lines in each and not
  worth an extra shared package.
- **Log format.** The TUI's Logs screen displays whatever lines
  the server writes; there is no shared formatter. The TUI is a
  dumb renderer of log text.

If this list ever grows beyond a handful of items, the correct move
is a fourth `distensor-common` pure-Python package that both depend
on — not to let the TUI start importing from `distensor`. The
layering rule holds.

---

## Distribution & install paths

Three supported paths in v1, all documented in the Mac README:

1. **Curl-pipe (primary).** One command, no prerequisites.
   ```bash
   DISTENSOR_API_KEY=dt_p_... curl -fsSL https://<cloud-api>/install/macos.sh | bash
   ```
   Installs into `~/.distensor/venv`, sets up the LaunchAgent, and
   tells the user to run `distensor`.

2. **pip (developers).** Explicit for users who want to manage their
   own environment.
   ```bash
   pip install --extra-index-url https://<cloud-api>/install/simple \
       distensor-server distensor-tui
   distensor-server setup          # Interactive credential entry
   distensor-server start          # Or run in foreground
   distensor                       # Open the TUI
   ```

3. **.pkg (paused, M5).** Signed, double-click installer for
   non-technical providers. Not in v1.

---

## Observability

**Local logs** — Supervisor log file at
`~/.distensor/distensor-server.log` with 10MB rotation, 3 rotated
files kept. Contains everything Node writes to stdout/stderr plus
supervisor lifecycle events (start, reconnect, stop, errors).

**Local metrics** — Exposed via the `/metrics` status endpoint. Not
pushed anywhere — the cloud hub already receives periodic heartbeat
metrics over gRPC via the Node's existing `_collect_worker_metrics`
path, and that stays the cloud's source of truth.

**Crash reporting** — Not in v1. If a provider hits a crash, they
copy-paste logs into a GitHub issue. M4 adds an optional anonymized
crash upload via the cloud API, opt-in in Settings.

**Telemetry** — No anonymous usage telemetry in v1. The heartbeat
itself already tells the cloud the worker is alive and healthy;
nothing further is needed.

---

## Security model

- **Local status endpoint binds only to 127.0.0.1**, never to
  0.0.0.0 or a routable address. No authentication on the local
  endpoint — file permissions on `~/.distensor/server.port` are the
  boundary.
- **API key storage** — keychain is the default; chmod-600 JSON file
  is the fallback with a warning.
- **Installer does not require sudo.** Everything lives under
  `~/.distensor/` and `~/Library/LaunchAgents/`. System-level install
  is explicitly out of scope.
- **TLS for hub connections** — unchanged from the existing
  `distensor.node` behavior. Configurable via env vars and config
  file.
- **No remote code execution surface in the supervisor.** The status
  endpoint is read-only in v1. M3's action endpoints (restart, quit)
  still only run on the local loopback and require no network input.
- **Signed distributions** — the curl-pipe install runs an unsigned
  bash script in v1 (TOFU via HTTPS). M5's `.pkg` install uses
  Developer ID signing and notarization for Gatekeeper compliance.

---

## Testing strategy

**Unit tests** — `tests/distributions/server/` for supervisor,
credential, and config logic. `tests/distributions/tui/` for Textual
app composition, screens, and the status client (mocked HTTP).

**Status endpoint contract tests** — schema tests against each
endpoint that fail if fields are renamed or removed, enforcing the
"additive-only" contract.

**TUI pilot tests** — Textual's `run_test` pilot drives the app
through all screens, the onboarding modal, and the disconnected-state
banner. This is what the existing M1 prototype does; keep that
pattern.

**Integration test** — A single end-to-end test that starts
`distensor-server` against a dummy hub (or with hub disabled), waits
for the status endpoint to respond, then drives the TUI against it
and asserts the dashboard renders real values (not mocks). Runs in
CI on macOS (later: linux + windows).

**Manual smoke tests** — On a real Apple Silicon Mac: curl-pipe
install against a running cloud API, verify LaunchAgent loads,
verify `distensor` opens the TUI with real data, verify uninstall
cleans up.

---

## Cross-platform roadmap

The architecture is designed so adding Linux or Windows is additive.
The split:

| Concern | v1 (Mac) | Linux | Windows |
|---|---|---|---|
| `distensor-server` supervisor | ✅ | ✅ (unchanged) | ✅ (unchanged) |
| `distensor` TUI | ✅ | ✅ (unchanged) | ✅ (unchanged, `keyring` picks right backend) |
| Status endpoint | TCP loopback | TCP loopback | TCP loopback |
| Credential store | macOS Keychain (keyring) | Secret Service (keyring) | Windows Credential Locker (keyring) |
| Service manager | LaunchAgent | systemd-user unit | Windows Service |
| Compute backend | MLX + MPS | CUDA / ROCm | CUDA (via WSL2 initially) |
| Distribution dir | `macos/` | `linux/` | `windows/` |
| Installer format | `install.sh` + `.pkg` | `install.sh` + `.deb`/`.rpm` | `.msi` |

Each new platform is a new sibling under
`packages/distributions/` — the server and TUI code are shared
verbatim. The only server-side additions are a small
`service_manager.py` strategy (LaunchAgent vs systemd vs
Windows-SCM), selected at runtime based on `sys.platform`.

---

## Milestones

### M1 — Foundation

**Goal:** A provider can curl-pipe install on an Apple Silicon Mac,
open `distensor`, and see real data about their running node.

M1 is split into three sequential PRs so the unknowns (HTTP contract,
Textual quirks, LaunchAgent + PEP 503 index) can be validated
independently. Each PR leaves the repo in a working state.

#### M1a — Server and status endpoint

**Goal:** `distensor-server run` hosts a `NodeDaemon` in-process
against a hub, and `curl http://127.0.0.1:50054/status` returns real
data. No TUI yet.

Scope:
- Create `packages/distributions/server/` with `pyproject.toml`
  depending on `distensor[worker-mlx]` and `keyring`.
- `distensor-server run` wires up `Supervisor` → `NodeDaemon` +
  `StatusServer` + log capture + signal handling.
- `StatusServer` (stdlib `ThreadingHTTPServer`) serving `/status`,
  `/metrics`, `/health`, `/logs`, `/config` with the schemas in the
  "Status endpoint contract" section, and a placeholder
  `POST /cloud/proxy` (see "Cloud API proxy" section) that returns
  501 Not Implemented in M1a so the route is reserved in the frozen
  contract.
- `~/.distensor/server.port` lifecycle: written after successful
  bind, unlinked on clean shutdown (`atexit` + signal handlers),
  0600 perms. Stale-file handling documented.
- Credential storage via `keyring` with chmod-600 JSON fallback.
  Fallback path logs a warning.
- `distensor-server` subcommands: `run`, `setup`, `status`, `logs`.
  The `start`/`stop`/`restart` wrappers around `launchctl` land in
  M1c with the LaunchAgent.
- Contract tests enforcing the "additive-only" rule on the status
  endpoint schemas.
- Integration test that launches `distensor-server run` against the
  existing sandbox coordinator (`make sandbox-up` without the
  worker containers) and asserts `/status` reports a connected node.

**Out of scope for M1a:** TUI, installer, LaunchAgent, cloud API
changes, log rotation (plain append is fine — M2 replaces it).

#### M1b — TUI

**Goal:** `distensor` opens a Textual app that renders live data
from the M1a status endpoint.

Scope:
- Create `packages/distributions/tui/` with `pyproject.toml`
  depending on `textual` and `httpx`. **Does not depend on
  `distensor`** (see "Packaging layering" below).
- Four screens: Dashboard, Health, Logs, Settings (read-only in M1,
  actions land in M3).
- Onboarding modal (credential input → cloud validation → health
  grid → supervisor start → dashboard transition).
- `StatusClient` reads port from `~/.distensor/server.port` at
  startup and on change. ECONNREFUSED and missing-file both render
  as "server offline" with retry; neither is a crash.
- Textual `run_test` pilot tests covering each screen, the
  onboarding flow, and the disconnected-state banner.
- A manual smoke test checklist in `packages/distributions/tui/README.md`.

**Out of scope for M1b:** Installer, LaunchAgent, any changes to the
server, any cloud API changes. The onboarding flow's "start the
supervisor" step shells out to a command that `which`-resolves at
runtime so the TUI can be developed before the LaunchAgent exists.

#### M1c — Installer, LaunchAgent, cloud API

**Goal:** Curl-pipe install on a fresh Mac drops both packages in
place, loads the LaunchAgent, and tells the user to run `distensor`.

Scope:
- `packages/distributions/macos/` containing `install.sh.tmpl`,
  `com.distensor.server.plist`, `uninstall.sh`. Contents of the old
  `packaging/macos/` directory are moved here as part of this PR
  (`packaging/macos/` is removed in the same PR).
- Installer unloads any pre-v1 `com.distensor.node` LaunchAgent
  before loading the new one.
- New cloud API install router at
  `distensor/cloud/api/routers/install.py`:
  - `GET /install/macos.sh` — renders `install.sh.tmpl` with the
    calling host as the default package index.
  - `GET /install/simple/distensor/`,
    `/install/simple/distensor-server/`,
    `/install/simple/distensor-tui/` — PEP 503 index pages listing
    wheels uploaded to the existing Railway volume.
- New `GET /auth/me` route on the existing
  `distensor/cloud/api/routers/auth.py` router. Returns the
  authenticated caller's account id and role, or 401. Used by the
  TUI onboarding flow's cloud validation step.
- `distensor-server start`, `stop`, `restart` subcommands wrapping
  `launchctl`.
- Uninstall script preserves `~/.distensor/distensor-server.log` to
  `/tmp/distensor-server-uninstall-<timestamp>.log` before removing
  `~/.distensor/`, so a provider filing a support issue still has
  their logs.
- Provider runbook at
  `docs/runbooks/providers/install-macos.rst` updated to the new
  install path and TUI.
- End-to-end manual smoke test: clean Mac, curl-pipe install, reboot,
  verify LaunchAgent reloads, run `distensor`, verify uninstall.

**Out of scope for M1 (any sub-PR):**
- Signed `.pkg` (M5).
- Action endpoints (rotate/restart/quit from the TUI) (M3).
- Any non-Mac platform (M6/M7).
- Log rotation implementation (M2 — append-only is fine until then).
- `distensor-server doctor` backend smoke test (M2).

### M2 — Polish and sandbox parity

- `distensor-server doctor` — one-shot environment health probe
  used by the installer. Goes beyond import checks: runs a trivial
  matmul on each candidate backend (MLX, MPS, CPU) and reports
  which backends can actually allocate and execute. An importable
  backend that fails a 16x16 matmul is reported as broken, not OK.
- Log rotation actually implemented (M1a just appends).
- `/status` includes current training step and loss history
  (wraparound circular buffer of last 100 steps).
- Dashboard shows a sparkline for loss and memory over the last
  100 samples.
- Integration test: spin up a sandbox coordinator + a
  `distensor-server` + a trainer, run a scenario, assert the TUI
  reflects the job's progress in real time.
- Prometheus-format scrape endpoint at `/metrics/prom` for power users
  who want to wire into Grafana.

### M3 — Actions

- Settings actions wired to endpoints: rotate API key, restart
  server, quit server, uninstall.
- `distensor-server` adds authenticated write endpoints (local-only).
- TUI's Health screen shows a "Fix it" button next to failing checks
  (e.g. "Re-install MLX" shells out to `uv pip install mlx`).
- Config reload without restart.

### M4 — Crash reporting and updates

- Opt-in anonymized crash upload via cloud API (Settings toggle).
- Version check banner: "0.3.0 is available" in the TUI footer.
- "Update now" button that re-runs the curl-pipe installer.
- `distensor-server --version` and `distensor --version` print matching
  versions or a warning if out of sync.

### M5 — Signed distribution

- Apple Developer ID certificate, `.pkg` signing, notarization.
- `packages/distributions/macos/build-pkg.sh` un-paused.
- Cloud API serves signed `.pkg` alongside the `install.sh` script.
- Homebrew tap as a secondary path for developers.

### M6 — Linux

- `packages/distributions/linux/` with systemd-user unit template,
  `install.sh` for the same curl-pipe UX.
- CUDA path tested; ROCm path tracked separately.
- Same `distensor-server` and `distensor` binaries, no code changes.
- Documentation sibling to the Mac runbook.

### M7 — Windows

- `packages/distributions/windows/` with a Windows Service registration
  approach, `.msi` installer.
- WSL2 pass-through for CUDA.
- Probably requires more iteration than M6 — Windows service installs
  and Python venvs interact in annoying ways.

### M8 — Native Mac wrapper (optional)

- SwiftUI menu-bar `.app` that shells out to the same `distensor-server`
  commands and reads the same status endpoint.
- Adds a Dock-less menu-bar presence and a first-run window for
  non-technical providers.
- Does not replace the TUI — the TUI remains the power-user surface.

---

## Open questions

1. **Config file format.** TOML is the Python ecosystem default (and
   what `pyproject.toml` already uses). Going with TOML unless someone
   objects. YAML is rejected for this use case — providers shouldn't
   need to learn YAML indentation rules.

2. **Should `distensor-server` merge with `distensor-node-daemon`?**
   Current position: no. `distensor-node-daemon` stays as the raw CLI
   for sandbox and CI; `distensor-server` is the supervisor with
   lifecycle and status endpoint for the app. They share a common
   core (`distensor.node.NodeDaemon`) but have different contracts.

3. **Credential encryption at rest (file fallback).** The file backend
   stores the API key in plaintext chmod-600 JSON. Good enough for
   single-user machines; not good enough if we ever promote this to
   multi-user systems. Acceptable for v1 because keychain is the
   default and the file backend is only used on systems without one.

4. **Port conflict handling.** Default status port is 50054. If
   occupied, supervisor picks a random free port and writes it to
   `server.port`. Is that behavior clear to users, or should we fail
   loudly and require explicit override? Going with "pick random +
   log a warning" in M1; revisit if it confuses people.

5. **Multiple nodes on one host.** Advanced use case: run two
   supervisors against two GPUs on the same Linux machine. The port
   file and config file would need namespace support
   (`~/.distensor/<node_id>/server.port`). Not a v1 concern.

6. **Distribution versioning.** `distensor-server` and `distensor-tui`
   pinned to the same version as the main `distensor` library and
   released together? Or independent semver? Going with locked
   versioning in v1 — they ship as a set — and revisit once the
   release cadence stabilizes.

7. **Cloud API auth for TUI.** *Resolved.* The supervisor proxies
   cloud API requests via `POST /cloud/proxy` (see "Cloud API proxy"
   section). The TUI never holds the provider API key. The route is
   reserved as a 501 stub in M1a and implemented in M3.

8. **Binary name `distensor` reserved for the TUI.** The unsuffixed
   binary belongs to the provider TUI. A future trainer CLI, if one
   exists, ships as `distensor-trainer` or stays as
   `python -m distensor ...`. This is deliberate: the provider TUI is
   the surface most users type by hand, and trainers already launch
   via scripts. Revisit only if trainer UX demands the short name.

---

## Explicit non-goals

Re-stating to avoid scope creep:

- No native GUI in v1.
- No .pkg signing/notarization in v1 (M5).
- No Linux/Windows in v1 (M6/M7).
- No custom torch build.
- No embedded Python runtime (M5 with the signed .app).
- No crash reporting (M4).
- No auto-update mechanism (M4).
- No cloud API proxy for earnings/jobs (M3).
- No P2P NAT traversal debugging tools (debug surface is the Logs
  tab).
- No training-job submission from the TUI — that's a trainer concern,
  not a provider concern.
- No multi-node single-host support (see open question 5).

---

## Starting state (verified against `main`)

Before implementation begins, this is what the repo actually contains
that's relevant to this spec:

- `packaging/macos/` — `install.sh`, `build-pkg.sh`, `README.md`,
  `com.distensor.node.plist`. Moves to `packages/distributions/macos/`
  in M1c; plist is renamed during the move.
- `distensor/node/daemon.py` — `NodeDaemon` with the reconnect loop,
  `reconnect_count` property, and `start`/`stop` entry points. Reused
  verbatim by the supervisor.
- `distensor/node/services/compute.py` — holds `get_last_loss()` and
  shard state the supervisor's `/status` endpoint will expose.
- `distensor/node/server.py` — contains the existing
  `_collect_worker_metrics` path used for hub heartbeats, which stays
  the cloud's source of truth for fleet metrics. The local `/metrics`
  endpoint is a separate surface for the TUI.
- `distensor/cloud/api/routers/` — contains `admin.py`,
  `allocations.py`, `auth.py`, `runs.py`, `usage.py`, `workers.py`.
  No install router today; the one described in M1c is new.

There is no existing `distensor/provider/` package, no
`distensor/cloud/api/install_template.py`, no `plan/mac_app_v1/`, and
no `plan/provider_tui_v1/01-spec.md`. Earlier drafts of this spec
referenced those; they don't exist on `main` and there is nothing to
delete in M1. This section supersedes any such references.
