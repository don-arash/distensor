"""HTTP status endpoint for the supervisor.

Stdlib ThreadingHTTPServer bound to 127.0.0.1. The TUI and scripts
read this to display node state without importing distensor.node.

Routes:
    GET /status  — overall state, node info, active work
    GET /metrics — live gauges (memory, cpu, heartbeat age)
    GET /health  — environment checks
    GET /logs    — last N log lines
    GET /config  — non-secret configuration
    POST /cloud/proxy — reserved stub (501 in M1a)
"""

from __future__ import annotations

import json
import logging
import platform
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from distensor_server.log_capture import LogCapture

logger = logging.getLogger(__name__)


class StatusServer:
    """Loopback-only HTTP server exposing supervisor and node state.

    Args:
        state: Shared state dict updated by the supervisor.
        log_capture: Log capture instance for /logs endpoint.
        port: TCP port to bind (default 50054).
        port_file: Path to write the bound port to.
    """

    def __init__(
        self,
        state: dict[str, Any],
        log_capture: LogCapture,
        port: int = 50054,
        port_file: Path | None = None,
    ) -> None:
        self._state = state
        self._log_capture = log_capture
        self._port = port
        self._port_file = port_file
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None

    @property
    def bound_port(self) -> int | None:
        """Port the server is actually bound to."""
        return self._bound_port

    def start(self) -> None:
        """Bind and start serving in a background thread."""
        handler = _make_handler(self._state, self._log_capture)

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", self._port), handler)
        except OSError:
            # Port occupied — bind a free port, log warning
            logger.warning(
                "Port %d occupied, binding a free port", self._port
            )
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)

        self._bound_port = self._server.server_address[1]
        self._server.daemon_threads = True

        # Write port file before accepting connections
        if self._port_file:
            self._port_file.parent.mkdir(parents=True, exist_ok=True)
            self._port_file.write_text(str(self._bound_port))
            self._port_file.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0600

        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="status-server",
            daemon=True,
        )
        self._thread.start()
        logger.info("Status server listening on 127.0.0.1:%d", self._bound_port)

    def stop(self) -> None:
        """Shut down the server and clean up the port file."""
        if self._server:
            self._server.shutdown()
            self._server = None
        if self._port_file and self._port_file.exists():
            try:
                self._port_file.unlink()
            except OSError:
                pass


def _make_handler(state: dict[str, Any], log_capture: LogCapture):
    """Create a request handler class closed over shared state."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            query = parse_qs(parsed.query)

            routes = {
                "/status": self._handle_status,
                "/metrics": self._handle_metrics,
                "/health": self._handle_health,
                "/logs": self._handle_logs,
                "/config": self._handle_config,
            }
            handler_fn = routes.get(path)
            if handler_fn:
                handler_fn(query)
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")

            if path == "/cloud/proxy":
                self._send_json(501, {"error": "cloud_proxy_not_enabled"})
            else:
                self._send_json(404, {"error": "not_found"})

        def _handle_status(self, _query: dict) -> None:
            now = time.time()
            started_at = state.get("started_at", now)
            node_state = state.get("node", {})
            work_state = state.get("work", {})

            body = {
                "supervisor": {
                    "version": state.get("version", "0.1.0"),
                    "started_at": started_at,
                    "uptime_seconds": round(now - started_at, 1),
                    "reconnect_count": state.get("reconnect_count", 0),
                    "last_error": state.get("last_error"),
                },
                "node": {
                    "node_id": node_state.get("node_id"),
                    "connected": node_state.get("connected", False),
                    "hub_endpoint": state.get("hub_endpoint", ""),
                    "backend": node_state.get("backend", "unknown"),
                    "gpu_type": node_state.get("gpu_type", ""),
                    "device": node_state.get("device", "unknown"),
                    "api_key_set": state.get("api_key_set", False),
                },
                "work": {
                    "shards": work_state.get("shards", []),
                    "last_loss": work_state.get("last_loss"),
                    "last_grad_norm_max": work_state.get("last_grad_norm_max"),
                },
            }
            self._send_json(200, body)

        def _handle_metrics(self, _query: dict) -> None:
            metrics = state.get("metrics", {})
            body = {
                "memory": {
                    "allocated_bytes": metrics.get("memory_allocated_bytes", 0),
                    "total_bytes": metrics.get("memory_total_bytes", 0),
                    "utilization": metrics.get("memory_utilization", 0.0),
                },
                "cpu": {
                    "utilization": metrics.get("cpu_utilization", 0.0),
                },
                "heartbeat": {
                    "last_at": metrics.get("heartbeat_last_at"),
                    "age_seconds": _heartbeat_age(metrics.get("heartbeat_last_at")),
                    "last_ok": metrics.get("heartbeat_last_ok", False),
                    "last_error": metrics.get("heartbeat_last_error", ""),
                },
            }
            self._send_json(200, body)

        def _handle_health(self, _query: dict) -> None:
            checks = _run_health_checks(state)
            self._send_json(200, {"checks": checks})

        def _handle_logs(self, query: dict) -> None:
            tail = min(int(query.get("tail", ["200"])[0]), 2000)
            lines = log_capture.tail(tail)
            body = {
                "path": str(log_capture.path),
                "size_bytes": log_capture.size_bytes(),
                "rotated_at": None,
                "lines": lines,
            }
            self._send_json(200, body)

        def _handle_config(self, _query: dict) -> None:
            cfg = state.get("config", {})
            body = {
                "hub_endpoint": cfg.get("hub_endpoint", ""),
                "cloud_api_endpoint": cfg.get("cloud_api_endpoint", ""),
                "device": cfg.get("device", "auto"),
                "log_file": cfg.get("log_file", ""),
                "config_file": cfg.get("config_file", ""),
                "status_port": cfg.get("status_port", 50054),
                "node_id": cfg.get("node_id"),
            }
            self._send_json(200, body)

        def _send_json(self, code: int, body: dict) -> None:
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            # Suppress default stderr logging from BaseHTTPRequestHandler
            pass

    return Handler


def _heartbeat_age(last_at: float | None) -> float | None:
    if last_at is None:
        return None
    return round(time.time() - last_at, 1)


def _run_health_checks(state: dict[str, Any]) -> list[dict]:
    """Run environment health checks."""
    checks: list[dict] = []

    # Platform
    arch = platform.machine()
    system = platform.system()
    ver = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    is_apple_silicon = system == "Darwin" and arch == "arm64"
    detail = f"{system} {ver} ({arch})"
    if is_apple_silicon:
        detail += " — Apple Silicon"
    checks.append({"name": "platform", "ok": True, "detail": detail})

    # Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append({"name": "python", "ok": True, "detail": py_ver})

    # disTensor version
    try:
        import distensor

        dt_ver = getattr(distensor, "__version__", "unknown")
        checks.append({"name": "distensor", "ok": True, "detail": dt_ver})
    except ImportError:
        checks.append({"name": "distensor", "ok": False, "detail": "not installed"})

    # torch MPS
    try:
        import torch

        mps_avail = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
        detail = f"torch {torch.__version__}  mps={'available' if mps_avail else 'unavailable'}"
        checks.append({"name": "torch_mps", "ok": mps_avail or not is_apple_silicon, "detail": detail})
    except ImportError:
        checks.append({"name": "torch_mps", "ok": False, "detail": "torch not installed"})

    # MLX
    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "unknown")
        checks.append({"name": "mlx", "ok": True, "detail": f"mlx.core {mlx_ver}"})
    except ImportError:
        checks.append({
            "name": "mlx",
            "ok": not is_apple_silicon,
            "detail": "mlx not installed",
        })

    # Hub reachable
    hub = state.get("hub_endpoint", "")
    hub_connected = state.get("node", {}).get("connected", False)
    checks.append({
        "name": "hub_reachable",
        "ok": hub_connected,
        "detail": f"{hub}  {'connected' if hub_connected else 'unreachable'}",
    })

    # Keychain
    keychain_ok = False
    keychain_detail = "unknown"
    try:
        import keyring

        backend = keyring.get_keyring()
        name = type(backend).__name__
        keychain_ok = "fail" not in name.lower() and "null" not in name.lower()
        rw = "rw" if keychain_ok else "ro"
        keychain_detail = f"{name} ({rw})"
    except Exception:
        keychain_detail = "not available"
    checks.append({"name": "keychain", "ok": keychain_ok, "detail": keychain_detail})

    return checks
