"""Entry point for running the hub as a module."""

import argparse
import logging
import sys

from distensor.hub.config import HubConfig
from distensor.hub.server import Hub


def main() -> None:
    """Run the hub server."""
    parser = argparse.ArgumentParser(description="disTensor Hub Server")
    parser.add_argument("--port", type=int, default=50051, help="gRPC port")
    parser.add_argument("--no-auth", action="store_true", help="Disable authentication")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = HubConfig(
        port=args.port,
        auth_required=not args.no_auth,
    )

    hub = Hub(config)
    hub.start()

    logging.info(f"Hub started on port {args.port}")
    hub.wait_for_termination()


if __name__ == "__main__":
    main()

