"""Install router — serves the bash installer and PEP 503 package index.

The API server renders the installer with its own address baked in,
so every deployment (production, sandbox, local dev) serves an
installer that points providers at the correct hub and package index.

Endpoints:
    GET /install/macos.sh   — rendered bash installer for macOS
    GET /install/plist      — LaunchAgent plist template
    GET /install/simple/    — PEP 503 root index
    GET /install/simple/{package}/  — per-package index page
"""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Request, Response

logger = logging.getLogger(__name__)

router = APIRouter()

TEMPLATE_PATH = (
    Path(__file__).resolve().parents[4]
    / "distributions"
    / "macos"
    / "install.sh.tmpl"
)

PLIST_PATH = (
    Path(__file__).resolve().parents[4]
    / "distributions"
    / "macos"
    / "com.distensor.server.plist"
)

PACKAGES = ["distensor", "distensor-server", "distensor-tui"]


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
    base_url = str(request.base_url).rstrip("/")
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
    base_url = str(request.base_url).rstrip("/")
    hub_endpoint = _derive_hub_endpoint(request)
    html = f"""<!DOCTYPE html>
<html><head><title>Install disTensor Node</title>
<style>body{{font-family:monospace;max-width:700px;margin:2em auto;line-height:1.6}}
code{{background:#f4f4f4;padding:2px 6px;border-radius:3px}}
pre{{background:#1e1e1e;color:#d4d4d4;padding:1em;border-radius:6px;overflow-x:auto}}</style>
</head><body>
<h1>Install disTensor Node</h1>
<p>Run this on an Apple Silicon Mac (macOS 13+):</p>
<pre>DISTENSOR_API_KEY=dt_p_... curl -fsSL {base_url}/install/macos.sh | bash</pre>
<p>This installs the node supervisor and TUI dashboard, connects to
the hub at <code>{hub_endpoint}</code>, and starts the node as a
LaunchAgent.</p>
<p>After install, run <code>distensor</code> to open your dashboard.</p>
<h2>Other options</h2>
<ul>
<li><a href="{base_url}/install/macos.sh">Raw installer script</a></li>
<li><a href="{base_url}/install/simple/">Package index (PEP 503)</a></li>
</ul>
</body></html>"""
    return Response(content=html, media_type="text/html")


@router.get("/plist")
async def plist_template() -> Response:
    """Serve the LaunchAgent plist template for curl-pipe mode."""
    if PLIST_PATH.exists():
        content = PLIST_PATH.read_text()
        return Response(content=content, media_type="application/xml")
    return Response(content="Plist template not found", status_code=404)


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

    Lists wheels from the configured storage volume. In M1c this
    returns a placeholder — wheel hosting is wired up when the CI
    pipeline publishes artifacts.
    """
    if package not in PACKAGES:
        return Response(content="Package not found", status_code=404)

    html = f"""<!DOCTYPE html>
<html><head><title>Links for {package}</title></head>
<body><h1>Links for {package}</h1>
<!-- Wheels will be listed here once CI publishes them -->
</body></html>"""
    return Response(content=html, media_type="text/html")
