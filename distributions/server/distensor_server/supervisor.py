"""Supervisor — lifecycle manager for a single in-process Node.

The Supervisor owns three long-lived pieces:
- A NodeDaemon running the compute node
- A StatusServer thread serving the local HTTP endpoint
- Signal handlers for graceful shutdown
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import signal
import threading
import time
from typing import Any

from distensor.node.config import NodeConfig
from distensor.node.daemon import NodeDaemon
from distensor_server import __version__
from distensor_server.config import ServerConfig
from distensor_server.log_capture import LogCapture
from distensor_server.status_server import StatusServer

logger = logging.getLogger(__name__)


class Supervisor:
    """Manages the lifecycle of a NodeDaemon and its status server.

    Args:
        config: Resolved server configuration.
        node_config: Configuration for the underlying Node.
        log_capture: Log capture instance.
    """

    def __init__(
        self,
        config: ServerConfig,
        node_config: NodeConfig,
        log_capture: LogCapture,
    ) -> None:
        self._config = config
        self._node_config = node_config
        self._log_capture = log_capture

        # Shared mutable state read by the status server
        self._state: dict[str, Any] = {
            "version": __version__,
            "started_at": time.time(),
            "hub_endpoint": config.hub_endpoint,
            "api_key_set": config.api_key is not None or node_config.api_key is not None,
            "reconnect_count": 0,
            "last_error": None,
            "node": {},
            "work": {},
            "metrics": {},
            "config": {
                "hub_endpoint": config.hub_endpoint,
                "cloud_api_endpoint": config.cloud_api_endpoint,
                "device": config.device,
                "log_file": str(config.log_file),
                "config_file": str(config.config_file),
                "status_port": config.status_port,
                "node_id": config.node_id,
            },
        }

        self._daemon = NodeDaemon(node_config)
        self._status_server = StatusServer(
            state=self._state,
            log_capture=log_capture,
            port=config.status_port,
            port_file=config.port_file,
        )
        self._stop_event = threading.Event()
        self._metrics_thread: threading.Thread | None = None

    def run(self) -> int:
        """Run the supervisor (blocking).

        Returns:
            Exit code (0 for clean shutdown, 1 for error).
        """
        self._install_signal_handlers()

        # Start log capture
        self._log_capture.start()

        logger.info("=" * 50)
        logger.info("disTensor Server v%s", __version__)
        logger.info("=" * 50)
        logger.info("Hub:          %s", self._config.hub_endpoint)
        logger.info("Device:       %s", self._config.device)
        logger.info("Status port:  %s", self._config.status_port)
        logger.info("Log file:     %s", self._config.log_file)
        logger.info("-" * 50)

        # Start status server first so the TUI can discover us
        self._status_server.start()

        # Register atexit to clean port file on unexpected exit
        atexit.register(self._cleanup)

        # Start metrics polling thread
        self._metrics_thread = threading.Thread(
            target=self._poll_metrics,
            name="metrics-poller",
            daemon=True,
        )
        self._metrics_thread.start()

        # Run the daemon (blocking)
        try:
            self._daemon.run()
        except Exception as e:
            logger.error("Supervisor error: %s", e, exc_info=True)
            self._state["last_error"] = str(e)
            return 1
        finally:
            self._cleanup()

        return 0

    def _poll_metrics(self) -> None:
        """Periodically update state from the running node."""
        while not self._stop_event.is_set():
            self._update_state()
            self._stop_event.wait(0.5)

    def _update_state(self) -> None:
        """Read current node state into the shared status dict."""
        node = self._daemon.node
        self._state["reconnect_count"] = self._daemon.reconnect_count

        if node is None:
            self._state["node"] = {"connected": False}
            self._state["work"] = {"shards": [], "last_loss": None, "last_grad_norm_max": None}
            return

        # Node info
        backend_name = "unknown"
        gpu_type = ""
        with contextlib.suppress(Exception):
            backend_name = type(node._backend).__name__.replace("Backend", "").lower()
        with contextlib.suppress(Exception):
            gpu_type = node._backend.capabilities().device_name

        self._state["node"] = {
            "node_id": node.node_id,
            "connected": True,
            "backend": backend_name,
            "gpu_type": gpu_type,
            "device": self._config.device,
        }

        # Work / shards
        shards_info = []
        compute = getattr(node, "_compute_service", None)
        if compute is not None:
            for shard_id, shard in getattr(compute, "_shards", {}).items():
                meta = getattr(shard, "metadata", None)
                if meta:
                    shards_info.append({
                        "job_id": meta.job_id,
                        "stage_id": meta.stage_id,
                        "pp_stage": meta.pp_stage,
                        "dp_rank": meta.dp_rank,
                        "tp_rank": meta.tp_rank,
                        "layer_count": len(meta.layer_names),
                        "is_first_stage": meta.is_first_stage,
                        "is_last_stage": meta.is_last_stage,
                    })

            self._state["work"] = {
                "shards": shards_info,
                "last_loss": compute.get_last_loss(),
                "last_grad_norm_max": _max_grad_norm(compute.get_last_grad_norms()),
            }
        else:
            self._state["work"] = {"shards": [], "last_loss": None, "last_grad_norm_max": None}

        # Metrics from node's own collector
        try:
            wm = node._collect_worker_metrics()
            mem_total = int(node._backend.capabilities().memory_total_bytes)
            self._state["metrics"] = {
                "memory_allocated_bytes": wm.memory_allocated_bytes,
                "memory_total_bytes": mem_total,
                "memory_utilization": wm.memory_utilization,
                "cpu_utilization": wm.cpu_utilization,
                "heartbeat_last_at": time.time(),
                "heartbeat_last_ok": True,
                "heartbeat_last_error": "",
            }
        except Exception as e:
            self._state["metrics"]["heartbeat_last_ok"] = False
            self._state["metrics"]["heartbeat_last_error"] = str(e)

    def _install_signal_handlers(self) -> None:
        """Install SIGINT/SIGTERM handlers for graceful shutdown."""

        def _handle(signum, frame):
            del frame
            sig_name = signal.Signals(signum).name
            logger.info("Received %s, shutting down...", sig_name)
            self.stop()

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def stop(self) -> None:
        """Trigger clean shutdown."""
        self._stop_event.set()
        self._daemon.stop()

    def _cleanup(self) -> None:
        """Final cleanup: stop status server and log capture."""
        self._stop_event.set()
        self._status_server.stop()
        self._log_capture.stop()
        logger.info("Supervisor stopped.")


def _max_grad_norm(norms: dict[str, float] | None) -> float | None:
    if not norms:
        return None
    return max(norms.values())
