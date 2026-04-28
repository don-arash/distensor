"""Worker-side health snapshot collection."""

import platform
import sys
import time

from distensor.proto import HealthCheck, Timestamp, WorkerHealth


def collect_health(*, hub_endpoint: str, hub_connected: bool) -> WorkerHealth:
    """Collect a point-in-time health snapshot for the worker.

    Args:
        hub_endpoint: Hub address string (host:port).
        hub_connected: Whether the worker currently has an active hub connection.

    Returns:
        WorkerHealth proto with all checks populated and captured_at set.
    """
    checks: list[HealthCheck] = []

    arch = platform.machine()
    system = platform.system()
    ver = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    is_apple_silicon = system == "Darwin" and arch == "arm64"
    detail = f"{system} {ver} ({arch})"
    if is_apple_silicon:
        detail += " — Apple Silicon"
    checks.append(HealthCheck(name="platform", ok=True, detail=detail))

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(HealthCheck(name="python", ok=True, detail=py_ver))

    try:
        import distensor

        dt_ver = getattr(distensor, "__version__", "unknown")
        checks.append(HealthCheck(name="distensor", ok=True, detail=dt_ver))
    except ImportError:
        checks.append(HealthCheck(name="distensor", ok=False, detail="not installed"))

    try:
        import torch

        mps_avail = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
        checks.append(
            HealthCheck(
                name="torch_mps",
                ok=mps_avail or not is_apple_silicon,
                detail=f"torch {torch.__version__}  mps={'available' if mps_avail else 'unavailable'}",
            )
        )
    except ImportError:
        checks.append(HealthCheck(name="torch_mps", ok=False, detail="torch not installed"))

    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "unknown")
        checks.append(HealthCheck(name="mlx", ok=True, detail=f"mlx.core {mlx_ver}"))
    except ImportError:
        checks.append(HealthCheck(name="mlx", ok=not is_apple_silicon, detail="mlx not installed"))

    checks.append(
        HealthCheck(
            name="hub_reachable",
            ok=hub_connected,
            detail=f"{hub_endpoint}  {'connected' if hub_connected else 'unreachable'}",
        )
    )

    keychain_ok = False
    keychain_detail = "not available"
    try:
        import keyring

        backend = keyring.get_keyring()
        name = type(backend).__name__
        keychain_ok = "fail" not in name.lower() and "null" not in name.lower()
        rw = "rw" if keychain_ok else "ro"
        keychain_detail = f"{name} ({rw})"
    except Exception:
        pass
    checks.append(HealthCheck(name="keychain", ok=keychain_ok, detail=keychain_detail))

    now = time.time()
    return WorkerHealth(
        checks=checks,
        captured_at=Timestamp(seconds=int(now), nanos=int((now - int(now)) * 1e9)),
    )
