"""Entry point for running a compute node as a module."""

import argparse
import logging

from distensor.node.config import NodeConfig
from distensor.node.server import Node


def main() -> None:
    """Run the compute node server."""
    parser = argparse.ArgumentParser(description="disTensor Compute Node")
    parser.add_argument("--hub", type=str, default="localhost:50051", help="Hub endpoint")
    parser.add_argument("--port", type=int, default=50052, help="gRPC port")
    parser.add_argument("--p2p-port", type=int, default=50053, help="P2P port")
    parser.add_argument("--node-id", type=str, default=None, help="Node ID")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device")
    parser.add_argument("--api-key", type=str, default=None, help="API key for auth")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = NodeConfig(
        hub_endpoint=args.hub,
        port=args.port,
        p2p_port=args.p2p_port,
        node_id=args.node_id,
        device=args.device,
        api_key=args.api_key,
    )

    node = Node(config)
    node.start()

    logging.info(f"Node {args.node_id or 'auto'} started on port {args.port}")
    node.wait_for_termination()


if __name__ == "__main__":
    main()

