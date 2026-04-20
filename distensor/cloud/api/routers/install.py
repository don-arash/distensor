"""Install router — serves the bash installer and provider-install pages.

The API server renders the installer with its own address baked in,
so every deployment (production, sandbox, local dev) serves an
installer that points providers at the correct hub.

Python packages are published to PyPI directly
(``pip install distensor[-server|-tui]``); this router no longer
serves a PEP 503 index.

Endpoints:
    GET /install/              — provider node install page
    GET /install/sdk           — trainer SDK install page
    GET /install/macos.sh      — rendered bash installer for macOS
    GET /install/uninstall.sh  — macOS uninstall script
    GET /install/plist         — LaunchAgent plist template
    GET /install/hub-ca.pem    — hub TLS CA (when bundled)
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
    """Derive the gRPC hub endpoint from the HTTP request.

    The hub runs on the same host as the API server. The gRPC port
    is read from the cloud config stored in app state, defaulting
    to 50051.
    """
    host = urlparse(str(request.base_url)).hostname or "localhost"
    grpc_port = 50051
    config = getattr(request.app.state, "config", None)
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
