"""Self-update mechanism for the provider node.

Design:
    ~/.distensor/venvs/{version}/         one venv per installed version
    ~/.distensor/venv -> venvs/{version}  active version (symlink)

An update:
    1. Queries PyPI for the latest `distensor-server` version.
    2. Skips if already current, or if the node is actively serving a run.
    3. Creates a fresh venv at ~/.distensor/venvs/{new}/.
    4. Installs the new versions of distensor-server + distensor-tui.
    5. Atomically flips the `venv` symlink to the new directory.
    6. Restarts the service via launchctl (macOS) or systemctl --user (Linux).
    7. Waits for the status endpoint to report healthy; rolls back on failure.
    8. Garbage-collects older venvs (keeps the 2 most recent).

The updater runs briefly and exits. It does NOT hold the venv it was
invoked from open after the subprocess steps complete, so keeping the
last two generations avoids a self-delete race with the scheduler.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

from distensor_server.config import DISTENSOR_DIR, load_config

logger = logging.getLogger(__name__)

PYPI_JSON_URL = "https://pypi.org/pypi/{pkg}/json"
VENVS_ROOT = DISTENSOR_DIR / "venvs"
ACTIVE_VENV = DISTENSOR_DIR / "venv"
PACKAGES = ("distensor-server", "distensor-tui")
HEALTHCHECK_TIMEOUT_S = 45
HEALTHCHECK_POLL_S = 2
KEEP_VENV_GENERATIONS = 2


@dataclass
class UpdateResult:
    """Outcome of an update attempt."""

    current_version: str | None
    latest_version: str | None
    updated: bool
    rolled_back: bool
    reason: str


def run_update(*, dry_run: bool = False, force: bool = False) -> UpdateResult:
    """Check for and apply an update.

    Args:
        dry_run: Resolve versions but take no filesystem action.
        force: Reinstall even if versions match (useful for broken installs).

    Returns:
        Summary of what happened.
    """
    config = load_config()
    if not getattr(config, "auto_update", True) and not force:
        # Config is authoritative — the scheduler still fires, but the
        # user opted out. Record it so the log makes sense.
        return UpdateResult(_current_version(), None, False, False, "auto-update disabled")

    current = _current_version()
    try:
        latest = _pypi_latest("distensor-server")
    except urllib.error.URLError as e:
        return UpdateResult(current, None, False, False, f"pypi unreachable: {e}")

    logger.info("Updater: current=%s latest=%s", current, latest)

    if current == latest and not force:
        return UpdateResult(current, latest, False, False, "already current")

    if _node_busy(config.status_port):
        return UpdateResult(current, latest, False, False, "node busy — skipping update")

    if dry_run:
        return UpdateResult(current, latest, False, False, "dry-run")

    new_venv = VENVS_ROOT / latest
    previous_target = _resolve_active()
    try:
        _build_venv(new_venv, latest)
    except subprocess.CalledProcessError as e:
        logger.error("Updater: venv build failed: %s", e)
        shutil.rmtree(new_venv, ignore_errors=True)
        return UpdateResult(current, latest, False, False, f"pip install failed: {e}")

    _flip_symlink(ACTIVE_VENV, new_venv)
    _restart_service()

    if _wait_healthy(config.status_port):
        _gc_old_venvs(keep=KEEP_VENV_GENERATIONS, active=new_venv)
        return UpdateResult(current, latest, True, False, "updated")

    # Rollback
    logger.error("Updater: health check failed — rolling back to %s", previous_target)
    if previous_target is not None:
        _flip_symlink(ACTIVE_VENV, previous_target)
        _restart_service()
        _wait_healthy(config.status_port)
    shutil.rmtree(new_venv, ignore_errors=True)
    return UpdateResult(current, latest, False, True, "health check failed, rolled back")


# ---------------------------------------------------------------------------


def _current_version() -> str | None:
    try:
        return _pkg_version("distensor-server")
    except PackageNotFoundError:
        return None


def _pypi_latest(pkg: str) -> str:
    url = PYPI_JSON_URL.format(pkg=pkg)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())
    return data["info"]["version"]


def _node_busy(status_port: int) -> bool:
    """Return True if the node is connected and holds at least one shard.

    We treat 'holds a shard' as 'a run is active' — killing the process
    mid-forward would drop the gradient contribution for its peers.
    Connection failures return False (node is down, safe to update).
    """
    try:
        url = f"http://127.0.0.1:{status_port}/status"
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read())
    except Exception:
        return False
    node = data.get("node") or {}
    work = data.get("work") or {}
    return bool(node.get("connected")) and bool(work.get("shards"))


def _build_venv(venv_dir: Path, target_version: str) -> None:
    """Create a fresh venv and install pinned package versions."""
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv not found on PATH — cannot build new venv")
    subprocess.run([uv, "venv", str(venv_dir), "--python", "3.11"], check=True)
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(venv_dir)
    specs = [f"{pkg}=={target_version}" for pkg in PACKAGES]
    subprocess.run([uv, "pip", "install", *specs], check=True, env=env)


def _resolve_active() -> Path | None:
    """Return the current target of the active-venv symlink, if any."""
    if not ACTIVE_VENV.exists() and not ACTIVE_VENV.is_symlink():
        return None
    try:
        return ACTIVE_VENV.resolve(strict=True)
    except OSError:
        return None


def _flip_symlink(link: Path, target: Path) -> None:
    """Atomically repoint `link` at `target` using rename()."""
    link.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=link.parent, prefix=".venv-link-"))
    staged = tmp / "link"
    os.symlink(target, staged)  # noqa: PTH211
    os.replace(staged, link)  # noqa: PTH105 — atomic rename semantics
    shutil.rmtree(tmp, ignore_errors=True)


def _restart_service() -> None:
    """Restart the running supervisor via the platform service manager."""
    system = platform.system()
    if system == "Darwin":
        uid = os.getuid()
        label = "com.distensor.server"
        subprocess.run(
            ["launchctl", "kickstart", "-k", f"gui/{uid}/{label}"],
            check=False,
        )
    elif system == "Linux":
        subprocess.run(
            ["systemctl", "--user", "restart", "distensor-server.service"],
            check=False,
        )
    else:
        logger.warning("Updater: no restart handler for %s", system)


def _wait_healthy(status_port: int) -> bool:
    """Poll the status endpoint until it reports a connected node."""
    deadline = time.monotonic() + HEALTHCHECK_TIMEOUT_S
    url = f"http://127.0.0.1:{status_port}/status"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                data = json.loads(resp.read())
            if (data.get("node") or {}).get("connected"):
                return True
        except Exception:
            pass
        time.sleep(HEALTHCHECK_POLL_S)
    return False


def _gc_old_venvs(*, keep: int, active: Path) -> None:
    """Remove old version venvs, preserving the `keep` most recent."""
    if not VENVS_ROOT.is_dir():
        return
    entries = [p for p in VENVS_ROOT.iterdir() if p.is_dir()]
    entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old in entries[keep:]:
        if old == active:
            continue
        logger.info("Updater: removing old venv %s", old)
        shutil.rmtree(old, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """Entry point when invoked via `python -m distensor_server.updater`."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] updater: %(message)s",
    )
    parser = argparse.ArgumentParser(prog="distensor-updater")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Reinstall even if current")
    args = parser.parse_args(argv)
    result = run_update(dry_run=args.dry_run, force=args.force)
    logger.info("Updater: %s", result.reason)
    return 0 if not result.rolled_back else 1


if __name__ == "__main__":
    sys.exit(main())
