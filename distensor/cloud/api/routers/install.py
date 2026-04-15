"""Install router — serves the bash installer and PEP 503 package index.

The API server renders the installer with its own address baked in,
so every deployment (production, sandbox, local dev) serves an
installer that points providers at the correct hub and package index.

Endpoints:
    GET /install/            — provider node install page
    GET /install/sdk         — trainer SDK install page
    GET /install/macos.sh    — rendered bash installer for macOS
    GET /install/uninstall.sh — macOS uninstall script
    GET /install/plist       — LaunchAgent plist template
    GET /install/simple/     — PEP 503 root index
    GET /install/simple/{package}/  — per-package index page
    GET /install/wheels/{filename}  — wheel file download
"""

from __future__ import annotations

import hashlib
import logging
import re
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

WHEELS_DIR = _ASSETS / "wheels"
PACKAGES = ["distensor", "distensor-server", "distensor-tui"]

# Wheel filename spec: {name}-{ver}(-{build})?-{pytag}-{abitag}-{platform}.whl
_WHEEL_RE = re.compile(r"^(?P<name>[A-Za-z0-9]([A-Za-z0-9._]*[A-Za-z0-9])?)-(?P<ver>.+?)-.+\.whl$")


def _normalize(name: str) -> str:
    """PEP 503 normalize: lowercase, runs of [-_.] become '-'."""
    return re.sub(r"[-_.]+", "-", name).lower()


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
    addresses so the installer targets the correct hub and index.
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


@router.get("/simple/")
async def simple_index() -> Response:
    """PEP 503 root index listing all packages."""
    links = "\n".join(f'<a href="{pkg}/">{pkg}</a>' for pkg in PACKAGES)
    html = f"""<!DOCTYPE html>
<html><head><title>disTensor Package Index</title></head>
<body><h1>disTensor Package Index</h1>
{links}
</body></html>"""
    return Response(content=html, media_type="text/html")


@router.get("/simple/{package}/")
async def package_index(package: str) -> Response:
    """PEP 503 per-package index page.

    Scans the wheels directory for matching .whl files and returns
    download links with sha256 hashes per PEP 503.
    """
    normalized = _normalize(package)
    if normalized not in [_normalize(p) for p in PACKAGES]:
        return Response(content="Package not found", status_code=404)

    links: list[str] = []
    if WHEELS_DIR.is_dir():
        for whl in sorted(WHEELS_DIR.glob("*.whl")):
            m = _WHEEL_RE.match(whl.name)
            if not m:
                continue
            if _normalize(m.group("name")) != normalized:
                continue
            sha = hashlib.sha256(whl.read_bytes()).hexdigest()
            href = f"../../wheels/{whl.name}#sha256={sha}"
            links.append(f'<a href="{href}">{whl.name}</a>')

    link_html = "\n".join(links) if links else "<!-- No wheels published yet -->"
    html = f"""<!DOCTYPE html>
<html><head><title>Links for {package}</title></head>
<body><h1>Links for {package}</h1>
{link_html}
</body></html>"""
    return Response(content=html, media_type="text/html")


@router.get("/wheels/{filename}")
async def download_wheel(filename: str) -> Response:
    """Serve a wheel file from the wheels directory."""
    path = WHEELS_DIR / filename
    if not path.is_file() or not filename.endswith(".whl"):
        return Response(content="Not found", status_code=404)
    # Prevent path traversal
    if path.resolve().parent != WHEELS_DIR.resolve():
        return Response(content="Not found", status_code=404)
    return FileResponse(path, media_type="application/zip", filename=filename)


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
