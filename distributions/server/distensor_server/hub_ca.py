"""Hub CA auto-fetch for containerized and headless deployments.

When ``DISTENSOR_HUB_CA_URL`` is set, the supervisor downloads the hub's
CA certificate before launching the node daemon and exports
``DISTENSOR_HUB_TLS_CA`` pointing at the downloaded file. This lets a
single ``docker run`` one-liner target a self-signed hub (e.g. the
development Railway deployment) without volume-mounting or pre-curling
the cert.

The fetch runs on every start — the PEM is small and picks up CA
rotations without manual cleanup. An explicit ``DISTENSOR_HUB_TLS_CA``
always wins; we never overwrite a user-provided path. Any fetch failure
is loud (exits the supervisor) rather than silently falling back to an
insecure channel.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CA_PATH = Path.home() / ".distensor" / "hub-ca.pem"
FETCH_TIMEOUT_SECONDS = 10


class HubCAFetchError(RuntimeError):
    """Raised when the hub CA cannot be fetched or is malformed."""


def fetch_hub_ca_if_configured() -> Path | None:
    """Fetch the hub CA from ``DISTENSOR_HUB_CA_URL`` if configured.

    No-op when ``DISTENSOR_HUB_CA_URL`` is unset, or when
    ``DISTENSOR_HUB_TLS_CA`` already points at a user-provided path.

    On success, writes the PEM to ``DISTENSOR_HUB_CA_PATH`` (default
    ``~/.distensor/hub-ca.pem``), exports ``DISTENSOR_HUB_TLS_CA`` with
    that path, and defaults ``DISTENSOR_HUB_TLS`` to ``1`` if unset.

    Returns:
        The path the CA was written to, or ``None`` if nothing was fetched.

    Raises:
        HubCAFetchError: If the URL cannot be fetched or the response is
            not a PEM certificate.
    """
    url = os.environ.get("DISTENSOR_HUB_CA_URL", "").strip()
    if not url:
        return None
    if os.environ.get("DISTENSOR_HUB_TLS_CA"):
        logger.info("DISTENSOR_HUB_TLS_CA already set; skipping hub CA fetch")
        return None

    dest = Path(os.environ.get("DISTENSOR_HUB_CA_PATH", str(DEFAULT_CA_PATH)))

    try:
        with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_SECONDS) as resp:
            data = resp.read()
    except Exception as e:
        raise HubCAFetchError(f"Failed to fetch hub CA from {url}: {e}") from e

    if b"BEGIN CERTIFICATE" not in data:
        raise HubCAFetchError(
            f"Fetched hub CA from {url} is not a PEM certificate "
            f"({len(data)} bytes)"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    os.environ["DISTENSOR_HUB_TLS_CA"] = str(dest)
    os.environ.setdefault("DISTENSOR_HUB_TLS", "1")
    logger.info("Fetched hub CA from %s → %s", url, dest)
    return dest
