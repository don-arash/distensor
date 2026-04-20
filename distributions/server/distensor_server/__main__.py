"""CLI entry point for distensor-server.

Subcommands:
    run     — Foreground run (used by LaunchAgent)
    setup   — Interactive credential setup
    status  — Print one-line status, exit code = state
    logs    — Print log file path, optionally tail
    start   — Load LaunchAgent (M1c)
    stop    — Unload LaunchAgent (M1c)
    restart — Stop then start (M1c)
    update  — Check PyPI and apply a rollback-safe update
    config  — Get/set a config value (e.g. `config set auto-update off`)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path

from distensor_server.config import (
    DEFAULT_PORT_FILE,
    load_config,
)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="distensor-server",
        description="disTensor node supervisor with status endpoint",
    )
    sub = parser.add_subparsers(dest="command")

    # --- run ---
    run_p = sub.add_parser("run", help="Run the supervisor (foreground)")
    run_p.add_argument("--hub", type=str, help="Hub endpoint")
    run_p.add_argument("--device", type=str, help="Compute device")
    run_p.add_argument("--node-id", type=str, help="Node ID")
    run_p.add_argument("--status-port", type=int, help="Status HTTP port")
    run_p.add_argument("--log-file", type=str, help="Log file path")
    run_p.add_argument("--config", type=str, help="Config file path")
    run_p.add_argument(
        "--tls",
        action="store_true",
        default=None,
        help="Connect to the hub over TLS using the system trust store "
        "(required for HTTPS-fronted hubs like Railway).",
    )
    run_p.add_argument(
        "--tls-ca",
        type=str,
        default=None,
        help="Path to a custom CA bundle (PEM) for verifying the hub. Implies --tls.",
    )
    run_p.add_argument(
        "--advertise-host",
        type=str,
        default=None,
        help="Hostname/IP to advertise to the hub. Use when the local hostname "
        "is not reachable from the hub or peer workers (NAT, container bridge, "
        "port-mapped). Falls back to DISTENSOR_NODE_HOST/HOSTNAME.",
    )
    run_p.add_argument(
        "--advertise-port",
        type=int,
        default=None,
        help="External compute port to advertise (use when the container's "
        "internal compute port is remapped). Defaults to the bound port.",
    )
    run_p.add_argument(
        "--advertise-p2p-port",
        type=int,
        default=None,
        help="External P2P port to advertise. Defaults to the bound P2P port.",
    )

    # --- setup ---
    setup_p = sub.add_parser("setup", help="Store provider API key")
    setup_p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (reads from stdin if 'STDIN', prompts interactively if omitted)",
    )
    setup_p.add_argument("--hub", type=str, help="Hub endpoint for credential storage")

    # --- status ---
    sub.add_parser("status", help="Print one-line status")

    # --- logs ---
    logs_p = sub.add_parser("logs", help="Print log file path or tail")
    logs_p.add_argument("--tail", type=int, default=0, help="Tail N lines")

    # --- start / stop / restart (M1c stubs) ---
    sub.add_parser("start", help="Start via LaunchAgent")
    sub.add_parser("stop", help="Stop via LaunchAgent")
    sub.add_parser("restart", help="Restart via LaunchAgent")

    # --- update ---
    update_p = sub.add_parser("update", help="Check PyPI and apply an update")
    update_p.add_argument("--dry-run", action="store_true", help="Print plan without acting")
    update_p.add_argument("--force", action="store_true", help="Reinstall even if current")

    # --- config ---
    config_p = sub.add_parser("config", help="Read or modify a config value")
    config_sub = config_p.add_subparsers(dest="config_action")
    get_p = config_sub.add_parser("get", help="Print a config value")
    get_p.add_argument("key")
    set_p = config_sub.add_parser("set", help="Set a config value")
    set_p.add_argument("key")
    set_p.add_argument("value")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    handlers = {
        "run": lambda: _cmd_run(args),
        "setup": lambda: _cmd_setup(args),
        "status": lambda: _cmd_status(),
        "logs": lambda: _cmd_logs(args),
        "start": lambda: _cmd_launchctl("start"),
        "stop": lambda: _cmd_launchctl("stop"),
        "restart": lambda: _cmd_launchctl("restart"),
        "update": lambda: _cmd_update(args),
        "config": lambda: _cmd_config(args, config_p),
    }
    handler = handlers.get(args.command)
    if handler:
        handler()
    else:
        parser.print_help()
        sys.exit(1)


def _cmd_run(args: argparse.Namespace) -> None:
    """Run the supervisor in the foreground."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from pathlib import Path

    from distensor.comm import TLSConfig
    from distensor.node.config import NodeConfig
    from distensor_server.credentials import load_credentials
    from distensor_server.hub_ca import HubCAFetchError, fetch_hub_ca_if_configured
    from distensor_server.log_capture import LogCapture
    from distensor_server.supervisor import Supervisor

    try:
        fetch_hub_ca_if_configured()
    except HubCAFetchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    config = load_config(
        hub=args.hub,
        device=args.device,
        node_id=args.node_id,
        status_port=args.status_port,
        log_file=args.log_file,
        config_file=args.config,
        tls=args.tls,
        tls_ca=args.tls_ca,
        advertise_host=args.advertise_host,
        advertise_port=args.advertise_port,
        advertise_p2p_port=args.advertise_p2p_port,
    )

    # Resolve credentials — refuse to start without one
    creds = load_credentials(config.hub_endpoint)
    api_key = config.api_key or (creds.api_key if creds else None)

    if not api_key:
        print(
            "ERROR: No API key configured. Set one with:\n"
            "  distensor-server setup\n"
            "  or pass DISTENSOR_API_KEY=dt_p_... as an environment variable",
            file=sys.stderr,
        )
        sys.exit(1)

    tls_config: TLSConfig | None = None
    if config.tls or config.tls_ca:
        tls_config = TLSConfig(
            root_certs_path=Path(config.tls_ca) if config.tls_ca else None,
        )

    node_config = NodeConfig(
        hub_endpoint=config.hub_endpoint,
        device=config.device,
        node_id=config.node_id,
        port=config.node_port,
        p2p_port=config.p2p_port,
        api_key=api_key,
        tls_config=tls_config,
        advertise_host=config.advertise_host,
        advertise_port=config.advertise_port,
        advertise_p2p_port=config.advertise_p2p_port,
    )

    log_capture = LogCapture(config.log_file)

    supervisor = Supervisor(
        config=config,
        node_config=node_config,
        log_capture=log_capture,
    )
    code = supervisor.run()
    sys.exit(code)


def _cmd_setup(args: argparse.Namespace) -> None:
    """Interactive credential setup."""
    from distensor_server.config import load_config
    from distensor_server.credentials import store_credentials

    config = load_config(hub=args.hub)

    if args.api_key == "STDIN":
        api_key = sys.stdin.readline().strip()
    elif args.api_key:
        api_key = args.api_key
    else:
        api_key = input("Paste your provider API key (starts with dt_p_): ").strip()

    if not api_key:
        print("No API key provided.", file=sys.stderr)
        sys.exit(1)

    backend = store_credentials(api_key, config.hub_endpoint)
    print(f"API key stored via {backend}.")


def _cmd_status() -> None:
    """Print one-line status from the running server."""
    port = _read_port()
    if port is None:
        print("server offline (no port file)")
        sys.exit(2)

    try:
        data = _fetch(port, "/status")
        node = data.get("node", {})
        sup = data.get("supervisor", {})
        connected = "connected" if node.get("connected") else "disconnected"
        node_id = node.get("node_id", "unknown")
        uptime = int(sup.get("uptime_seconds", 0))
        print(f"{connected}  node={node_id}  uptime={uptime}s  backend={node.get('backend')}")
        sys.exit(0 if node.get("connected") else 1)
    except Exception:
        print("server offline (connection refused)")
        sys.exit(2)


def _cmd_logs(args: argparse.Namespace) -> None:
    """Print log file path or tail lines."""
    port = _read_port()
    if port is None or args.tail == 0:
        from distensor_server.config import DEFAULT_LOG_FILE

        print(DEFAULT_LOG_FILE)
        if port and args.tail > 0:
            data = _fetch(port, f"/logs?tail={args.tail}")
            for line in data.get("lines", []):
                print(line)
        return

    try:
        data = _fetch(port, f"/logs?tail={args.tail}")
        for line in data.get("lines", []):
            print(line)
    except Exception:
        print(f"Server unreachable on port {port}", file=sys.stderr)
        sys.exit(2)


def _cmd_launchctl(action: str) -> None:
    """Start/stop/restart the LaunchAgent."""
    import subprocess

    plist = Path.home() / "Library" / "LaunchAgents" / "com.distensor.server.plist"

    if action == "stop" or action == "restart":
        if plist.exists():
            subprocess.run(["launchctl", "unload", str(plist)], check=False)
            print("LaunchAgent unloaded.")
        else:
            print(f"Plist not found: {plist}", file=sys.stderr)
            if action == "stop":
                sys.exit(1)

    if action == "start" or action == "restart":
        if not plist.exists():
            print(f"Plist not found: {plist}", file=sys.stderr)
            print("Run the installer first: curl -fsSL https://<cloud-api>/install/macos.sh | bash")
            sys.exit(1)
        subprocess.run(["launchctl", "load", str(plist)], check=True)
        print("LaunchAgent loaded.")


def _cmd_update(args: argparse.Namespace) -> None:
    """Run an update cycle."""
    from distensor_server.updater import run_update

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] updater: %(message)s",
    )
    result = run_update(dry_run=args.dry_run, force=args.force)
    print(
        f"current={result.current_version} latest={result.latest_version} "
        f"updated={result.updated} rolled_back={result.rolled_back} — {result.reason}"
    )
    sys.exit(1 if result.rolled_back else 0)


_CONFIG_KEY_ALIASES = {"auto-update": "auto_update"}
_CONFIG_BOOL_VALUES = {
    "on": True,
    "off": False,
    "true": True,
    "false": False,
    "1": True,
    "0": False,
    "yes": True,
    "no": False,
}


def _cmd_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Read or write a single config value."""
    from distensor_server.config import load_config, set_config_value

    if args.config_action is None:
        parser.print_help()
        sys.exit(1)

    key = _CONFIG_KEY_ALIASES.get(args.key, args.key)
    if args.config_action == "get":
        cfg = load_config()
        if not hasattr(cfg, key):
            print(f"Unknown config key: {args.key}", file=sys.stderr)
            sys.exit(1)
        print(getattr(cfg, key))
        return

    # set
    raw = args.value.strip().lower()
    if key == "auto_update":
        if raw not in _CONFIG_BOOL_VALUES:
            print(
                f"Invalid value for auto-update: {args.value!r} "
                f"(expected on/off, true/false, yes/no)",
                file=sys.stderr,
            )
            sys.exit(1)
        set_config_value(key, _CONFIG_BOOL_VALUES[raw])
    else:
        set_config_value(key, args.value)
    print(f"{args.key} = {args.value}")


# --- helpers ---


def _read_port() -> int | None:
    """Read the status port from the port file."""
    if not DEFAULT_PORT_FILE.exists():
        return None
    try:
        return int(DEFAULT_PORT_FILE.read_text().strip())
    except (ValueError, OSError):
        return None


def _fetch(port: int, path: str) -> dict:
    """Fetch JSON from the local status endpoint."""
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read())


if __name__ == "__main__":
    main()
