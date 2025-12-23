# Plan 24: CLI & Entry Points

## Overview

Implement command-line interfaces for disTensor hub and node components. This includes unified CLI commands, configuration file support, and system service templates.

---

## Objectives

1. Create unified `distensor` CLI with subcommands
2. Implement `distensor-hub` entry point
3. Implement `distensor-node` entry point
4. Add YAML/TOML configuration file support
5. Provide systemd/launchd service templates

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 19: Hub | `Hub`, `HubConfig` |
| 20: Node | `Node`, `NodeConfig` |
| 01: Foundation | Core configuration patterns |

---

## Deliverables

### D24.1: Package Structure

```
distensor/
├── cli/
│   ├── __init__.py           # Main CLI entry point
│   ├── hub.py                # Hub subcommands
│   ├── node.py               # Node subcommands
│   ├── config.py             # Configuration file loading
│   └── utils.py              # CLI utilities
└── templates/
    ├── distensor-hub.service    # systemd unit file
    ├── distensor-node.service   # systemd unit file
    └── com.distensor.hub.plist  # launchd plist
```

### D24.2: Entry Points (`pyproject.toml`)

```toml
[project.scripts]
distensor = "distensor.cli:main"
distensor-hub = "distensor.hub:main"
distensor-node = "distensor.node:main"
```

### D24.3: Configuration File Support (`cli/config.py`)

```python
# distensor/cli/config.py
"""Configuration file loading for CLI."""

import os
from dataclasses import fields
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

# Config file search paths
CONFIG_PATHS = [
    Path("distensor.toml"),
    Path("distensor.yaml"),
    Path("distensor.yml"),
    Path.home() / ".distensor" / "config.toml",
    Path.home() / ".distensor" / "config.yaml",
    Path("/etc/distensor/config.toml"),
    Path("/etc/distensor/config.yaml"),
]


def find_config_file() -> Path | None:
    """Find the first existing config file.
    
    Returns:
        Path to config file, or None if not found.
    """
    for path in CONFIG_PATHS:
        if path.exists():
            return path
    return None


def load_config_file(path: Path) -> dict[str, Any]:
    """Load configuration from file.
    
    Supports TOML and YAML formats.
    
    Args:
        path: Path to config file.
        
    Returns:
        Configuration dictionary.
        
    Raises:
        ValueError: If file format is not supported.
    """
    suffix = path.suffix.lower()
    content = path.read_text()
    
    if suffix == ".toml":
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        return tomllib.loads(content)
    
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
            return yaml.safe_load(content)
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. "
                "Install with: pip install pyyaml"
            )
    
    raise ValueError(f"Unsupported config file format: {suffix}")


def merge_config(
    config_class: type[T],
    file_config: dict[str, Any],
    cli_args: dict[str, Any],
    env_prefix: str = "DISTENSOR_",
) -> T:
    """Merge configuration from file, CLI args, and environment.
    
    Priority (highest to lowest):
    1. CLI arguments
    2. Environment variables
    3. Config file
    4. Defaults
    
    Args:
        config_class: Dataclass type to create.
        file_config: Configuration from file.
        cli_args: Arguments from CLI.
        env_prefix: Prefix for environment variables.
        
    Returns:
        Configured instance.
    """
    merged = {}
    
    # Start with file config
    merged.update(file_config)
    
    # Override with environment variables
    for field in fields(config_class):
        env_name = f"{env_prefix}{field.name.upper()}"
        env_value = os.environ.get(env_name)
        if env_value is not None:
            # Type conversion
            if field.type == int:
                merged[field.name] = int(env_value)
            elif field.type == float:
                merged[field.name] = float(env_value)
            elif field.type == bool:
                merged[field.name] = env_value.lower() in ("true", "1", "yes")
            else:
                merged[field.name] = env_value
    
    # Override with CLI args (only non-None values)
    for key, value in cli_args.items():
        if value is not None:
            merged[key] = value
    
    # Filter to only valid fields
    valid_fields = {f.name for f in fields(config_class)}
    filtered = {k: v for k, v in merged.items() if k in valid_fields}
    
    return config_class(**filtered)


# Example config file format (TOML)
EXAMPLE_CONFIG_TOML = """\
# disTensor Configuration

[hub]
port = 50051
host = "0.0.0.0"
auth_required = true
node_timeout_seconds = 30.0
metrics_port = 9090

[node]
hub_endpoint = "localhost:50051"
port = 50052
p2p_port = 50053
device = "auto"
heartbeat_interval_seconds = 10.0

[auth]
# API key can also be set via DISTENSOR_API_KEY env var
# api_key = "dst_live_..."

[logging]
level = "INFO"
format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
"""


def generate_example_config() -> str:
    """Generate an example configuration file."""
    return EXAMPLE_CONFIG_TOML
```

### D24.4: CLI Utilities (`cli/utils.py`)

```python
# distensor/cli/utils.py
"""CLI utility functions."""

import logging
import signal
import sys
from typing import NoReturn


def setup_logging(
    level: str = "INFO",
    format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
) -> None:
    """Set up logging configuration.
    
    Args:
        level: Logging level.
        format: Log message format.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format,
        stream=sys.stderr,
    )


def handle_signals(shutdown_callback: callable) -> None:
    """Set up signal handlers for graceful shutdown.
    
    Args:
        shutdown_callback: Function to call on shutdown signal.
    """
    def handler(signum, frame):
        del signum, frame
        shutdown_callback()
    
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def print_banner(component: str, version: str) -> None:
    """Print startup banner.
    
    Args:
        component: Component name (e.g., "Hub", "Node").
        version: Version string.
    """
    banner = f"""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   disTensor {component:^10} v{version:<10}                      ║
║   Decentralized Distributed Training                     ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""
    print(banner)


def fatal_error(message: str, exit_code: int = 1) -> NoReturn:
    """Print error message and exit.
    
    Args:
        message: Error message.
        exit_code: Exit code.
    """
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(exit_code)
```

### D24.5: Main CLI (`cli/__init__.py`)

```python
# distensor/cli/__init__.py
"""Unified CLI for disTensor.

Usage:
    distensor hub start [options]
    distensor node start [options]
    distensor config generate
    distensor --version
"""

import argparse
import sys

from distensor import __version__


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="distensor",
        description="disTensor - Decentralized Distributed Training",
    )
    parser.add_argument(
        "--version", "-v",
        action="version",
        version=f"disTensor {__version__}",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Hub subcommand
    hub_parser = subparsers.add_parser("hub", help="Hub operations")
    hub_subparsers = hub_parser.add_subparsers(dest="hub_command")
    
    hub_start = hub_subparsers.add_parser("start", help="Start the hub")
    _add_hub_args(hub_start)
    
    # Node subcommand
    node_parser = subparsers.add_parser("node", help="Node operations")
    node_subparsers = node_parser.add_subparsers(dest="node_command")
    
    node_start = node_subparsers.add_parser("start", help="Start a node")
    _add_node_args(node_start)
    
    # Config subcommand
    config_parser = subparsers.add_parser("config", help="Configuration")
    config_subparsers = config_parser.add_subparsers(dest="config_command")
    
    config_subparsers.add_parser("generate", help="Generate example config")
    config_subparsers.add_parser("validate", help="Validate config file")
    
    # Parse args
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    
    # Dispatch
    if args.command == "hub":
        _handle_hub(args)
    elif args.command == "node":
        _handle_node(args)
    elif args.command == "config":
        _handle_config(args)


def _add_hub_args(parser: argparse.ArgumentParser) -> None:
    """Add hub CLI arguments."""
    parser.add_argument(
        "--port", "-p", type=int,
        help="Port to listen on (default: 50051)",
    )
    parser.add_argument(
        "--host", type=str,
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--config", "-c", type=str,
        help="Path to config file",
    )
    parser.add_argument(
        "--no-auth", action="store_true",
        help="Disable API key authentication",
    )
    parser.add_argument(
        "--metrics-port", type=int,
        help="Prometheus metrics port (default: 9090, 0 to disable)",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )


def _add_node_args(parser: argparse.ArgumentParser) -> None:
    """Add node CLI arguments."""
    parser.add_argument(
        "--hub", type=str,
        help="Hub endpoint (default: localhost:50051)",
    )
    parser.add_argument(
        "--port", "-p", type=int,
        help="Compute service port (default: 50052)",
    )
    parser.add_argument(
        "--p2p-port", type=int,
        help="P2P service port (default: 50053)",
    )
    parser.add_argument(
        "--device", type=str,
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--node-id", type=str,
        help="Node ID (default: auto-generated)",
    )
    parser.add_argument(
        "--config", "-c", type=str,
        help="Path to config file",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )


def _handle_hub(args: argparse.Namespace) -> None:
    """Handle hub subcommand."""
    if args.hub_command == "start":
        from distensor.cli.hub import start_hub
        start_hub(args)
    else:
        print("Usage: distensor hub start [options]")
        sys.exit(1)


def _handle_node(args: argparse.Namespace) -> None:
    """Handle node subcommand."""
    if args.node_command == "start":
        from distensor.cli.node import start_node
        start_node(args)
    else:
        print("Usage: distensor node start [options]")
        sys.exit(1)


def _handle_config(args: argparse.Namespace) -> None:
    """Handle config subcommand."""
    if args.config_command == "generate":
        from distensor.cli.config import generate_example_config
        print(generate_example_config())
    elif args.config_command == "validate":
        from distensor.cli.config import find_config_file, load_config_file
        path = find_config_file()
        if path is None:
            print("No config file found")
            sys.exit(1)
        try:
            load_config_file(path)
            print(f"Config file valid: {path}")
        except Exception as e:
            print(f"Config file invalid: {e}")
            sys.exit(1)
    else:
        print("Usage: distensor config [generate|validate]")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

### D24.6: Hub CLI (`cli/hub.py`)

```python
# distensor/cli/hub.py
"""Hub CLI commands."""

import argparse
from pathlib import Path

from distensor import __version__
from distensor.cli.config import find_config_file, load_config_file, merge_config
from distensor.cli.utils import fatal_error, handle_signals, print_banner, setup_logging


def start_hub(args: argparse.Namespace) -> None:
    """Start the hub server.
    
    Args:
        args: Parsed CLI arguments.
    """
    from distensor.hub import Hub, HubConfig
    
    setup_logging(args.log_level)
    print_banner("Hub", __version__)
    
    # Load config file if specified or found
    file_config = {}
    config_path = args.config
    if config_path:
        path = Path(config_path)
        if not path.exists():
            fatal_error(f"Config file not found: {config_path}")
        file_config = load_config_file(path).get("hub", {})
    else:
        path = find_config_file()
        if path:
            file_config = load_config_file(path).get("hub", {})
    
    # Build CLI args dict
    cli_args = {
        "port": args.port,
        "host": getattr(args, "host", None),
        "auth_required": not args.no_auth if args.no_auth else None,
        "metrics_port": getattr(args, "metrics_port", None),
    }
    
    # Merge config sources
    config = merge_config(
        HubConfig,
        file_config,
        cli_args,
        env_prefix="DISTENSOR_HUB_",
    )
    
    # Create and start hub
    hub = Hub(config)
    
    def shutdown():
        hub.stop()
    
    handle_signals(shutdown)
    
    hub.start()
    print(f"Hub listening on {config.host}:{config.port}")
    print("Press Ctrl+C to stop")
    
    hub.wait_for_termination()
```

### D24.7: Node CLI (`cli/node.py`)

```python
# distensor/cli/node.py
"""Node CLI commands."""

import argparse
from pathlib import Path

from distensor import __version__
from distensor.cli.config import find_config_file, load_config_file, merge_config
from distensor.cli.utils import fatal_error, handle_signals, print_banner, setup_logging


def start_node(args: argparse.Namespace) -> None:
    """Start a compute node.
    
    Args:
        args: Parsed CLI arguments.
    """
    from distensor.node import Node, NodeConfig
    from distensor.node.compute import detect_backend
    
    setup_logging(args.log_level)
    print_banner("Node", __version__)
    
    # Load config file if specified or found
    file_config = {}
    config_path = getattr(args, "config", None)
    if config_path:
        path = Path(config_path)
        if not path.exists():
            fatal_error(f"Config file not found: {config_path}")
        file_config = load_config_file(path).get("node", {})
    else:
        path = find_config_file()
        if path:
            file_config = load_config_file(path).get("node", {})
    
    # Build CLI args dict
    cli_args = {
        "hub_endpoint": args.hub,
        "port": args.port,
        "p2p_port": getattr(args, "p2p_port", None),
        "device": args.device,
        "node_id": getattr(args, "node_id", None),
    }
    
    # Merge config sources
    config = merge_config(
        NodeConfig,
        file_config,
        cli_args,
        env_prefix="DISTENSOR_NODE_",
    )
    
    # Detect backend and print info
    backend = detect_backend(prefer=config.device)
    caps = backend.capabilities()
    print(f"Compute backend: {caps.backend_type}")
    print(f"Device: {caps.device_name}")
    print(f"Memory: {caps.memory_total_gb:.1f} GB")
    
    # Create and start node
    node = Node(config)
    
    def shutdown():
        node.stop()
    
    handle_signals(shutdown)
    
    node.start()
    print(f"Node listening on port {config.port}, P2P port {config.p2p_port}")
    print(f"Connecting to hub at {config.hub_endpoint}")
    print("Press Ctrl+C to stop")
    
    node.wait_for_termination()
```

### D24.8: Systemd Service Templates

#### Hub Service (`templates/distensor-hub.service`)

```ini
# /etc/systemd/system/distensor-hub.service
[Unit]
Description=disTensor Hub - Orchestration Server
Documentation=https://docs.distensor.io
After=network.target

[Service]
Type=simple
User=distensor
Group=distensor
WorkingDirectory=/var/lib/distensor
ExecStart=/usr/local/bin/distensor-hub --config /etc/distensor/config.toml
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

# Security hardening
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
ReadWritePaths=/var/lib/distensor

# Resource limits
LimitNOFILE=65535
LimitNPROC=4096

[Install]
WantedBy=multi-user.target
```

#### Node Service (`templates/distensor-node.service`)

```ini
# /etc/systemd/system/distensor-node.service
[Unit]
Description=disTensor Node - Compute Node
Documentation=https://docs.distensor.io
After=network.target

[Service]
Type=simple
User=distensor
Group=distensor
WorkingDirectory=/var/lib/distensor
ExecStart=/usr/local/bin/distensor-node --config /etc/distensor/config.toml
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

# Environment for GPU access
Environment="CUDA_VISIBLE_DEVICES=0"

# Security hardening
NoNewPrivileges=true
ProtectHome=true
PrivateTmp=true

# Allow GPU access
SupplementaryGroups=video render

[Install]
WantedBy=multi-user.target
```

### D24.9: Launchd Plist (macOS)

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" 
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.distensor.hub</string>
    
    <key>ProgramArguments</key>
    <array>
        <string>/usr/local/bin/distensor-hub</string>
        <string>--config</string>
        <string>/etc/distensor/config.toml</string>
    </array>
    
    <key>RunAtLoad</key>
    <true/>
    
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    
    <key>StandardOutPath</key>
    <string>/var/log/distensor/hub.log</string>
    
    <key>StandardErrorPath</key>
    <string>/var/log/distensor/hub.error.log</string>
    
    <key>WorkingDirectory</key>
    <string>/var/lib/distensor</string>
</dict>
</plist>
```

---

## Usage Examples

### Starting Hub

```bash
# Basic
distensor hub start

# With options
distensor hub start --port 50051 --no-auth --log-level DEBUG

# With config file
distensor hub start --config /etc/distensor/config.toml

# Direct entry point
distensor-hub --port 50051
```

### Starting Node

```bash
# Basic (auto-detect device)
distensor node start --hub localhost:50051

# Force CPU
distensor node start --hub localhost:50051 --device cpu

# With custom ports
distensor node start --hub localhost:50051 --port 50052 --p2p-port 50053

# Direct entry point
distensor-node --hub localhost:50051 --device cuda
```

### Configuration

```bash
# Generate example config
distensor config generate > distensor.toml

# Validate config
distensor config validate
```

### systemd

```bash
# Install service
sudo cp distensor-hub.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable distensor-hub
sudo systemctl start distensor-hub

# Check status
sudo systemctl status distensor-hub
sudo journalctl -u distensor-hub -f
```

---

## Testing Strategy

### Unit Tests

1. **Config Loading:**
   - TOML parsing
   - YAML parsing
   - Config merging priority

2. **CLI Parsing:**
   - Argument validation
   - Subcommand routing

### Integration Tests

1. **End-to-End:**
   - Start hub via CLI
   - Start node via CLI
   - Verify connection

---

## Success Criteria

- [ ] `distensor hub start` starts hub correctly
- [ ] `distensor node start` starts node correctly
- [ ] Config file loading works (TOML and YAML)
- [ ] Environment variables override config file
- [ ] CLI args override environment variables
- [ ] `distensor-hub` shortcut works
- [ ] `distensor-node` shortcut works
- [ ] Service templates work with systemd

