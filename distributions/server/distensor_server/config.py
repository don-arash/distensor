"""Configuration resolution for distensor-server.

Precedence (highest first):
1. Command-line flags
2. Environment variables (DISTENSOR_*)
3. Config file (~/.distensor/config.toml)
4. Built-in defaults
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DISTENSOR_DIR = Path.home() / ".distensor"
DEFAULT_CONFIG_FILE = DISTENSOR_DIR / "config.toml"
DEFAULT_LOG_FILE = DISTENSOR_DIR / "distensor-server.log"
DEFAULT_PORT_FILE = DISTENSOR_DIR / "server.port"
DEFAULT_STATUS_PORT = 50054
DEFAULT_HUB_ENDPOINT = "localhost:50051"
DEFAULT_DEVICE = "auto"


@dataclass
class ServerConfig:
    """Resolved server configuration.

    Attributes:
        hub_endpoint: Hub gRPC address.
        device: Compute device selection.
        node_id: Unique node identifier.
        status_port: HTTP status endpoint port.
        log_file: Path to the supervisor log file.
        config_file: Path to the config file that was loaded.
        port_file: Path to the port advertisement file.
        api_key: Provider API key (resolved separately via credentials).
        cloud_api_endpoint: Cloud API base URL.
        node_port: gRPC compute service port.
        p2p_port: P2P tensor transfer port.
    """

    hub_endpoint: str = DEFAULT_HUB_ENDPOINT
    device: str = DEFAULT_DEVICE
    node_id: str | None = None
    status_port: int = DEFAULT_STATUS_PORT
    log_file: Path = DEFAULT_LOG_FILE
    config_file: Path = DEFAULT_CONFIG_FILE
    port_file: Path = DEFAULT_PORT_FILE
    api_key: str | None = None
    cloud_api_endpoint: str = ""
    node_port: int = 50052
    p2p_port: int = 50053
    tls: bool = False
    tls_ca: str | None = None
    advertise_host: str | None = None
    advertise_port: int | None = None
    advertise_p2p_port: int | None = None
    auto_update: bool = True


def load_config(
    *,
    hub: str | None = None,
    device: str | None = None,
    node_id: str | None = None,
    status_port: int | None = None,
    log_file: str | None = None,
    config_file: str | None = None,
    tls: bool | None = None,
    tls_ca: str | None = None,
    advertise_host: str | None = None,
    advertise_port: int | None = None,
    advertise_p2p_port: int | None = None,
) -> ServerConfig:
    """Load configuration with precedence: CLI > env > file > defaults.

    Args:
        hub: CLI override for hub endpoint.
        device: CLI override for compute device.
        node_id: CLI override for node ID.
        status_port: CLI override for status port.
        log_file: CLI override for log file path.
        config_file: CLI override for config file path.

    Returns:
        Resolved ServerConfig.
    """
    file_config = _load_config_file(Path(config_file) if config_file else DEFAULT_CONFIG_FILE)

    def _resolve(cli_val, env_key: str, file_key: str, default):
        if cli_val is not None:
            return cli_val
        env_val = os.environ.get(env_key)
        if env_val is not None:
            return env_val
        if file_key in file_config:
            return file_config[file_key]
        return default

    resolved_config_file = Path(config_file) if config_file else DEFAULT_CONFIG_FILE

    tls_resolved = _resolve(tls, "DISTENSOR_HUB_TLS", "tls", False)
    tls_ca_resolved = _resolve(tls_ca, "DISTENSOR_HUB_TLS_CA", "tls_ca", None)
    advertise_host_resolved = _resolve(
        advertise_host, "DISTENSOR_ADVERTISE_HOST", "advertise_host", None
    )
    advertise_port_resolved = _resolve(
        advertise_port, "DISTENSOR_ADVERTISE_PORT", "advertise_port", None
    )
    advertise_p2p_port_resolved = _resolve(
        advertise_p2p_port, "DISTENSOR_ADVERTISE_P2P_PORT", "advertise_p2p_port", None
    )
    auto_update_resolved = _resolve(None, "DISTENSOR_AUTO_UPDATE", "auto_update", True)

    return ServerConfig(
        hub_endpoint=_resolve(hub, "DISTENSOR_HUB_ENDPOINT", "hub_endpoint", DEFAULT_HUB_ENDPOINT),
        device=_resolve(device, "DISTENSOR_DEVICE", "device", DEFAULT_DEVICE),
        node_id=_resolve(node_id, "DISTENSOR_NODE_ID", "node_id", None),
        status_port=int(
            _resolve(status_port, "DISTENSOR_STATUS_PORT", "status_port", DEFAULT_STATUS_PORT)
        ),
        log_file=Path(_resolve(log_file, "DISTENSOR_LOG_FILE", "log_file", str(DEFAULT_LOG_FILE))),
        config_file=resolved_config_file,
        api_key=_resolve(None, "DISTENSOR_API_KEY", "api_key", None),
        cloud_api_endpoint=_resolve(None, "DISTENSOR_CLOUD_API", "cloud_api_endpoint", ""),
        node_port=int(_resolve(None, "DISTENSOR_NODE_PORT", "node_port", 50052)),
        p2p_port=int(_resolve(None, "DISTENSOR_P2P_PORT", "p2p_port", 50053)),
        tls=_coerce_bool(tls_resolved) or bool(tls_ca_resolved),
        tls_ca=tls_ca_resolved,
        advertise_host=advertise_host_resolved,
        advertise_port=int(advertise_port_resolved) if advertise_port_resolved else None,
        advertise_p2p_port=(
            int(advertise_p2p_port_resolved) if advertise_p2p_port_resolved else None
        ),
        auto_update=_coerce_bool(auto_update_resolved),
    )


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _load_config_file(path: Path) -> dict:
    """Load TOML config file, returning empty dict if missing."""
    if not path.exists():
        return {}
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]

    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
        logger.info("Loaded config from %s", path)
        return data.get("server", data)
    except Exception:
        logger.warning("Failed to parse config file %s, using defaults", path, exc_info=True)
        return {}


def write_config_file(config: ServerConfig) -> None:
    """Write a config file at the standard location.

    Args:
        config: Configuration to persist.
    """
    config.config_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[server]",
        f'hub_endpoint = "{config.hub_endpoint}"',
        f'device = "{config.device}"',
        f"status_port = {config.status_port}",
        f'log_file = "{config.log_file}"',
        f'cloud_api_endpoint = "{config.cloud_api_endpoint}"',
        f"auto_update = {'true' if config.auto_update else 'false'}",
    ]
    if config.node_id:
        lines.append(f'node_id = "{config.node_id}"')
    config.config_file.write_text("\n".join(lines) + "\n")
    logger.info("Wrote config to %s", config.config_file)


def set_config_value(key: str, value: object, path: Path | None = None) -> None:
    """Set a single key in the config file, preserving other values.

    Args:
        key: Config key name (e.g. "auto_update").
        value: Value to set — bool, int, or str.
        path: Config file path (defaults to DEFAULT_CONFIG_FILE).
    """
    target = path or DEFAULT_CONFIG_FILE
    existing = _load_config_file(target) if target.exists() else {}
    existing[key] = value

    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["[server]"]
    for k, v in existing.items():
        if isinstance(v, bool):
            rendered = "true" if v else "false"
        elif isinstance(v, (int, float)):
            rendered = str(v)
        else:
            rendered = f'"{v}"'
        lines.append(f"{k} = {rendered}")
    target.write_text("\n".join(lines) + "\n")
    logger.info("Set %s=%s in %s", key, value, target)
