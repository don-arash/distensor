"""HTTP client for the distensor-server status endpoint.

Reads the port from ~/.distensor/server.port and polls the local
status server. All state the TUI displays comes through this client.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

PORT_FILE = Path.home() / ".distensor" / "server.port"
DEFAULT_TIMEOUT = 3.0


class StatusClient:
    """Async HTTP client targeting the local status endpoint.

    Args:
        host_override: Explicit host:port to use instead of reading the port file.
    """

    def __init__(self, host_override: str | None = None) -> None:
        self._host_override = host_override
        self._port: int | None = None
        self._client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT)

    @property
    def base_url(self) -> str | None:
        """Current base URL, or None if not resolvable."""
        if self._host_override:
            host = self._host_override
            if not host.startswith("http"):
                host = f"http://{host}"
            return host
        port = self._resolve_port()
        if port is None:
            return None
        return f"http://127.0.0.1:{port}"

    @property
    def available(self) -> bool:
        """Whether a base URL can be resolved."""
        return self.base_url is not None

    async def get_status(self) -> dict[str, Any] | None:
        """Fetch /status. Returns None if server is unreachable."""
        return await self._get("/status")

    async def get_metrics(self) -> dict[str, Any] | None:
        """Fetch /metrics."""
        return await self._get("/metrics")

    async def get_health(self) -> dict[str, Any] | None:
        """Fetch /health."""
        return await self._get("/health")

    async def get_logs(self, tail: int = 200) -> dict[str, Any] | None:
        """Fetch /logs."""
        return await self._get(f"/logs?tail={tail}")

    async def get_config(self) -> dict[str, Any] | None:
        """Fetch /config."""
        return await self._get("/config")

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def _get(self, path: str) -> dict[str, Any] | None:
        url = self.base_url
        if url is None:
            return None
        try:
            resp = await self._client.get(f"{url}{path}")
            resp.raise_for_status()
            return resp.json()
        except Exception:
            logger.debug("Status endpoint unreachable: %s%s", url, path, exc_info=True)
            return None

    def _resolve_port(self) -> int | None:
        """Read port from the port file, re-reading on each call."""
        try:
            self._port = int(PORT_FILE.read_text().strip())
            return self._port
        except (FileNotFoundError, ValueError, OSError):
            return None
