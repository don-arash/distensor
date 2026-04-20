"""Install router — serves the bash installer and provider-install pages.

The API server renders the installer with its own address baked in,
so every deployment (production, sandbox, local dev) serves an
installer that points providers at the correct hub.

Python packages are published to PyPI directly
(``pip install distensor[-server|-tui]``); this router no longer
serves a PEP 503 index.

Endpoints:
    GET /install/                    — provider node install page
    GET /install/sdk                 — trainer SDK install page
    GET /install/macos.sh            — rendered bash installer for macOS
    GET /install/uninstall.sh        — macOS uninstall script
    GET /install/plist               — LaunchAgent plist template
    GET /install/linux.sh            — rendered bash installer for Linux
    GET /install/linux-uninstall.sh  — Linux uninstall script
    GET /install/service             — systemd user unit template
    GET /install/updater-plist       — macOS updater LaunchAgent plist
    GET /install/distensor-server-update.service  — Linux updater oneshot unit
    GET /install/distensor-server-update.timer    — Linux updater timer
    GET /install/hub-ca.pem          — hub TLS CA (when bundled)
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)

router = APIRouter()

_ASSETS = Path(__file__).resolve().parent.parent / "assets"

TEMPLATE_PATH = _ASSETS / "install.sh.tmpl"
PLIST_PATH = _ASSETS / "com.distensor.server.plist"
UNINSTALL_PATH = _ASSETS / "uninstall.sh"
LINUX_TEMPLATE_PATH = _ASSETS / "linux-install.sh.tmpl"
LINUX_UNINSTALL_PATH = _ASSETS / "linux-uninstall.sh"
SERVICE_PATH = _ASSETS / "distensor-server.service"
UPDATER_PLIST_PATH = _ASSETS / "com.distensor.updater.plist"
UPDATE_SERVICE_PATH = _ASSETS / "distensor-server-update.service"
UPDATE_TIMER_PATH = _ASSETS / "distensor-server-update.timer"
INSTALL_PAGE_PATH = _ASSETS / "install.html"
INSTALL_SDK_PATH = _ASSETS / "install-sdk.html"
HUB_CA_PATH = _ASSETS / "hub-ca.pem"


def _base_url(request: Request) -> str:
    """Derive the external base URL, respecting reverse-proxy headers."""
    base = str(request.base_url).rstrip("/")
    proto = request.headers.get("x-forwarded-proto")
    if proto and base.startswith("http://"):
        base = f"{proto}://" + base[len("http://") :]
    return base


def _derive_hub_endpoint(request: Request) -> str:
    """Derive the gRPC hub endpoint advertised to provider installers.

    Priority:
    1. ``CloudConfig.advertised_hub_endpoint`` (set via env) — use when
       the hub is reachable at a different host/port than the API
       (e.g. Railway with a separate TCP proxy).
    2. Request hostname + ``CloudConfig.grpc_port`` — correct for
       single-host deployments (sandbox, local dev).
    """
    config = getattr(request.app.state, "config", None)
    if config is not None:
        advertised = getattr(config, "advertised_hub_endpoint", "") or ""
        if advertised:
            return advertised
    host = urlparse(str(request.base_url)).hostname or "localhost"
    grpc_port = 50051
    if config is not None:
        grpc_port = getattr(config, "grpc_port", 50051)
    return f"{host}:{grpc_port}"


@router.get("/macos.sh")
async def macos_installer(request: Request) -> Response:
    """Serve the rendered macOS installer script.

    Replaces template placeholders with the calling server's own
    address so the installer targets the correct hub.
    """
    base_url = _base_url(request)
    hub_endpoint = _derive_hub_endpoint(request)

    if TEMPLATE_PATH.exists():
        content = TEMPLATE_PATH.read_text()
    else:
        logger.warning("Installer template not found at %s", TEMPLATE_PATH)
        return Response(
            content="echo 'ERROR: Installer template not found on server' >&2; exit 1",
            media_type="text/plain",
            status_code=500,
        )

    rendered = content.replace("{{BASE_URL}}", base_url).replace("{{HUB_ENDPOINT}}", hub_endpoint)
    return Response(content=rendered, media_type="text/x-shellscript")


@router.get("/")
async def install_instructions(request: Request) -> Response:
    """Human-readable install page with the exact command to run."""
    base_url = _base_url(request)
    hub_endpoint = _derive_hub_endpoint(request)

    if not INSTALL_PAGE_PATH.exists():
        return Response(content="Install page not found", status_code=500)

    html = (
        INSTALL_PAGE_PATH.read_text()
        .replace("{{BASE_URL}}", base_url)
        .replace("{{HUB_ENDPOINT}}", hub_endpoint)
    )
    return Response(content=html, media_type="text/html")


@router.get("/sdk")
async def install_sdk(request: Request) -> Response:
    """Install page for the trainer-facing Python package."""
    base_url = _base_url(request)
    hub_endpoint = _derive_hub_endpoint(request)

    if not INSTALL_SDK_PATH.exists():
        return Response(content="SDK install page not found", status_code=500)

    html = (
        INSTALL_SDK_PATH.read_text()
        .replace("{{BASE_URL}}", base_url)
        .replace("{{HUB_ENDPOINT}}", hub_endpoint)
    )
    return Response(content=html, media_type="text/html")


@router.get("/plist")
async def plist_template() -> Response:
    """Serve the LaunchAgent plist template for curl-pipe mode."""
    if PLIST_PATH.exists():
        content = PLIST_PATH.read_text()
        return Response(content=content, media_type="application/xml")
    return Response(content="Plist template not found", status_code=404)


@router.get("/uninstall.sh")
async def uninstall_script() -> Response:
    """Serve the macOS uninstall script."""
    if UNINSTALL_PATH.exists():
        content = UNINSTALL_PATH.read_text()
        return Response(content=content, media_type="text/x-shellscript")
    return Response(
        content="echo 'ERROR: Uninstall script not found on server' >&2; exit 1",
        media_type="text/plain",
        status_code=500,
    )


@router.get("/linux.sh")
async def linux_installer(request: Request) -> Response:
    """Serve the rendered Linux installer script."""
    base_url = _base_url(request)
    hub_endpoint = _derive_hub_endpoint(request)

    if not LINUX_TEMPLATE_PATH.exists():
        logger.warning("Linux installer template not found at %s", LINUX_TEMPLATE_PATH)
        return Response(
            content="echo 'ERROR: Linux installer not found on server' >&2; exit 1",
            media_type="text/plain",
            status_code=500,
        )

    rendered = (
        LINUX_TEMPLATE_PATH.read_text()
        .replace("{{BASE_URL}}", base_url)
        .replace("{{HUB_ENDPOINT}}", hub_endpoint)
    )
    return Response(content=rendered, media_type="text/x-shellscript")


@router.get("/linux-uninstall.sh")
async def linux_uninstall_script() -> Response:
    """Serve the Linux uninstall script."""
    if LINUX_UNINSTALL_PATH.exists():
        return Response(
            content=LINUX_UNINSTALL_PATH.read_text(),
            media_type="text/x-shellscript",
        )
    return Response(
        content="echo 'ERROR: Linux uninstall script not found on server' >&2; exit 1",
        media_type="text/plain",
        status_code=500,
    )


@router.get("/service")
async def systemd_unit_template() -> Response:
    """Serve the systemd user unit template for curl-pipe mode."""
    if SERVICE_PATH.exists():
        return Response(content=SERVICE_PATH.read_text(), media_type="text/plain")
    return Response(content="systemd unit template not found", status_code=404)


@router.get("/updater-plist")
async def updater_plist_template() -> Response:
    """macOS updater LaunchAgent plist (curl-pipe mode)."""
    if UPDATER_PLIST_PATH.exists():
        return Response(content=UPDATER_PLIST_PATH.read_text(), media_type="application/xml")
    return Response(content="Updater plist not found", status_code=404)


@router.get("/distensor-server-update.service")
async def update_service_unit() -> Response:
    """Linux updater oneshot service unit (curl-pipe mode)."""
    if UPDATE_SERVICE_PATH.exists():
        return Response(content=UPDATE_SERVICE_PATH.read_text(), media_type="text/plain")
    return Response(content="Update service unit not found", status_code=404)


@router.get("/distensor-server-update.timer")
async def update_timer_unit() -> Response:
    """Linux updater timer unit (curl-pipe mode)."""
    if UPDATE_TIMER_PATH.exists():
        return Response(content=UPDATE_TIMER_PATH.read_text(), media_type="text/plain")
    return Response(content="Update timer unit not found", status_code=404)


@router.get("/hub-ca.pem")
async def hub_ca_pem() -> Response:
    """Serve the development hub's TLS certificate (public half).

    Providers fetch this at install / build time and pass it to the worker
    via ``--tls-ca`` so the worker can verify the hub's self-signed cert
    when connecting through the Railway TCP proxy. The corresponding
    private key is stored as a secret on the hub deployment and never
    leaves the server.

    Returns 404 when no cert is bundled with this deployment, so callers
    can downgrade gracefully (or fail loudly) instead of installing a
    truncated/empty file.
    """
    if not HUB_CA_PATH.is_file():
        return Response(content="hub-ca.pem not bundled with this deployment", status_code=404)
    return FileResponse(
        HUB_CA_PATH,
        media_type="application/x-pem-file",
        filename="hub-ca.pem",
    )
