# Distensor Desktop Worker

A native desktop app for contributing compute to the Distensor network.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Tauri App (this package)                                       │
│  ┌────────────────────────┐    ┌─────────────────────────────┐  │
│  │  React Frontend        │    │  Rust Backend               │  │
│  │  (Vite + @distensor/ui)│◄──►│  (spawn daemon, tray, IPC)  │  │
│  └────────────────────────┘    └──────────────┬──────────────┘  │
└───────────────────────────────────────────────┼─────────────────┘
                                                │ HTTP/WebSocket localhost:19283
                                                ▼
┌─────────────────────────────────────────────────────────────────┐
│  Python Daemon (PyInstaller binary)                             │
│  python/distensor/worker/                                       │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  ipc.py         │  │  daemon.py      │  │  backends/      │  │
│  │  (HTTP server)  │  │  (entry point)  │  │  (MLX/CUDA/CPU) │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
│         │                     │                                  │
│         │              WebSocket to Server                       │
│         │                     │                                  │
│         │                     ▼                                  │
│         │            ┌─────────────────────┐                     │
│         │            │  websocket_client.py│                     │
│         │            │  (real-time comms)  │                     │
│         │            └─────────────────────┘                     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                │ WebSocket ws://server:3001/ws/worker
                                ▼
                    ┌─────────────────────┐
                    │   Distensor Server  │
                    │   (Coordinator)     │
                    └─────────────────────┘
```

### Communication Flow

1. **Desktop App ↔ Daemon**: HTTP on localhost:19283 (commands) + WebSocket (real-time status)
2. **Daemon ↔ Server**: WebSocket for real-time task assignment and heartbeats (preferred), HTTP as fallback

## Prerequisites

- [Bun](https://bun.sh) v1.1+
- [Rust](https://rustup.rs) 1.75+
- [Python](https://python.org) 3.11+ with uv
- [Tauri CLI](https://tauri.app) v2

Install Tauri CLI:

```bash
cargo install tauri-cli --version "^2.0.0"
```

## Development

### 1. Install dependencies

From the monorepo root:

```bash
bun install
```

### 2. Build the Python daemon (optional for dev)

For development, you can run the daemon manually:

```bash
cd python
uv run python -m distensor.worker.daemon --port 19283
```

Or build the binary:

```bash
bun run build:daemon:darwin-arm64
```

### 3. Run the desktop app

```bash
bun run dev:desktop
```

This will:
- Start Vite dev server on port 1420
- Launch Tauri with hot reload
- Connect to the daemon on port 19283

## Building

### macOS (Apple Silicon)

```bash
# 1. Build the daemon binary
bun run build:daemon:darwin-arm64

# 2. Build the Tauri app
bun run build:desktop
```

Output: `client/desktop/src-tauri/target/release/bundle/dmg/Distensor_0.1.0_aarch64.dmg`

### macOS (Intel)

```bash
bun run build:daemon:darwin-x64
bun run build:desktop -- --target x86_64-apple-darwin
```

## Project Structure

```
client/desktop/
├── package.json           # Dependencies and scripts
├── vite.config.ts         # Vite configuration
├── tailwind.config.ts     # Tailwind CSS config
├── index.html             # HTML entry point
├── src/                   # React frontend
│   ├── main.tsx           # React entry point
│   ├── App.tsx            # Main app component
│   ├── pages/             # Page components
│   │   ├── Onboarding.tsx # First-run wizard
│   │   ├── Dashboard.tsx  # Main dashboard
│   │   └── Settings.tsx   # App settings
│   └── lib/               # Utilities
│       ├── daemon.tsx     # Daemon API client
│       └── tauri.ts       # Tauri IPC wrappers
└── src-tauri/             # Rust backend
    ├── Cargo.toml         # Rust dependencies
    ├── tauri.conf.json    # Tauri configuration
    └── src/
        ├── main.rs        # Entry point
        ├── lib.rs         # Library root
        ├── daemon.rs      # Daemon process management
        ├── tray.rs        # System tray
        └── commands.rs    # IPC commands
```

## Daemon API

The Python daemon exposes a local HTTP API on port 19283:

### HTTP Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/status` | GET | Get daemon status (includes task history) |
| `/hardware` | GET | Get hardware info and benchmark |
| `/start` | POST | Start worker loop (connects to server) |
| `/stop` | POST | Stop worker loop (disconnects from server) |
| `/auth` | POST | Store auth token for server authentication |

### WebSocket Endpoint

| Endpoint | Description |
|----------|-------------|
| `/ws` | Real-time status updates (pushed from daemon) |

### Status Response

```json
{
  "state": "running",
  "backend_type": "mlx",
  "device_name": "Apple M1 Pro",
  "earnings": 0.05,
  "jobs_completed": 3,
  "uptime_seconds": 3600,
  "coordinator_connected": true,
  "worker_id": "abc123",
  "current_task": {
    "task_id": "task-456",
    "job_id": "job-789",
    "operation": "train_epoch",
    "elapsed_seconds": 12.5
  },
  "task_history": [
    {
      "task_id": "task-123",
      "job_id": "job-456",
      "operation": "train_epoch",
      "compute_time_ms": 2500,
      "flops": 1.5e12,
      "success": true
    }
  ]
}
```

## Icons

Generate icons using:

```bash
cd src-tauri
tauri icon ../public/distensor.svg
```

