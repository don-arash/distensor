"""CLI entry point for the disTensor TUI.

Usage:
    distensor                    # Launch the TUI
    distensor --host URL         # Override status endpoint host
    distensor --log-level LEVEL  # TUI's own log level
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    """Launch the provider TUI."""
    parser = argparse.ArgumentParser(
        prog="distensor",
        description="disTensor provider dashboard",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override status endpoint host (default: read from ~/.distensor/server.port)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="TUI log level (default: WARNING)",
    )
    args = parser.parse_args(argv)

    from distensor_tui.app import ProviderApp

    app = ProviderApp(host_override=args.host, log_level=args.log_level)
    app.run()


if __name__ == "__main__":
    main()
