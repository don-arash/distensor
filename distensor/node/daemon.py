"""Long-running node daemon with auto-reconnect."""

import contextlib
import logging
import time

from distensor.node.config import NodeConfig
from distensor.node.server import Node

logger = logging.getLogger(__name__)


class NodeDaemon:
    """Long-running node process with auto-reconnect.

    The daemon wraps a Node and handles:
    - Automatic reconnection to hub on disconnect
    - Graceful restart on errors
    - Resource cleanup

    Example:
        daemon = NodeDaemon(NodeConfig(hub_endpoint="hub.distensor.io:50051"))
        daemon.run()  # Blocks until stopped
    """

    def __init__(self, config: NodeConfig) -> None:
        """Initialize the daemon.

        Args:
            config: Node configuration.
        """
        self._config = config
        self._node: Node | None = None
        self._running = False
        self._reconnect_count = 0

    @property
    def node(self) -> Node | None:
        """Get the current node instance."""
        return self._node

    @property
    def is_running(self) -> bool:
        """Check if the daemon is running."""
        return self._running

    @property
    def reconnect_count(self) -> int:
        """Get the number of reconnection attempts."""
        return self._reconnect_count

    def run(self) -> None:
        """Run the daemon (blocking).

        This method blocks until the daemon is stopped via signal
        or max reconnect attempts are exhausted.
        """
        self._running = True

        while self._running:
            try:
                # Create and start node
                self._node = Node(self._config)
                self._node.start()
                self._reconnect_count = 0

                # Wait for termination
                self._node.wait_for_termination()

            except KeyboardInterrupt:
                logger.info("Received interrupt, shutting down...")
                self._running = False

            except Exception as e:
                logger.error(f"Node error: {e}")
                self._handle_error()

            finally:
                if self._node is not None:
                    with contextlib.suppress(Exception):
                        self._node.stop()
                    self._node = None

    def _handle_error(self) -> None:
        """Handle node error with reconnect logic."""
        self._reconnect_count += 1

        max_attempts = self._config.max_reconnect_attempts
        if max_attempts > 0 and self._reconnect_count >= max_attempts:
            logger.error(f"Max reconnect attempts ({max_attempts}) reached, stopping")
            self._running = False
            return

        # Exponential backoff with cap at 5 minutes
        wait_time = min(
            self._config.reconnect_interval_seconds * (2 ** (self._reconnect_count - 1)),
            300.0,
        )
        logger.info(f"Reconnecting in {wait_time:.1f}s (attempt {self._reconnect_count})")
        time.sleep(wait_time)

    def stop(self) -> None:
        """Stop the daemon."""
        self._running = False
        if self._node is not None:
            self._node.stop()


def main() -> None:
    """CLI entry point for distensor-node daemon mode."""
    import argparse
    import signal

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="disTensor Node Daemon - Long-running compute node with auto-reconnect"
    )
    parser.add_argument(
        "--hub",
        type=str,
        default="localhost:50051",
        help="Hub endpoint (default: localhost:50051)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=50052,
        help="Compute service port (default: 50052)",
    )
    parser.add_argument(
        "--p2p-port",
        type=int,
        default=50053,
        help="P2P service port (default: 50053)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "rocm", "mlx", "mps", "cpu"],
        help="Compute device (default: auto)",
    )
    parser.add_argument(
        "--node-id",
        type=str,
        default=None,
        help="Node ID (default: auto-generated)",
    )
    parser.add_argument(
        "--max-reconnect",
        type=int,
        default=0,
        help="Max reconnection attempts (default: 0 = unlimited)",
    )
    parser.add_argument(
        "--reconnect-interval",
        type=float,
        default=5.0,
        help="Initial reconnect interval in seconds (default: 5.0)",
    )
    args = parser.parse_args()

    config = NodeConfig(
        hub_endpoint=args.hub,
        port=args.port,
        p2p_port=args.p2p_port,
        device=args.device,
        node_id=args.node_id,
        max_reconnect_attempts=args.max_reconnect,
        reconnect_interval_seconds=args.reconnect_interval,
    )

    daemon = NodeDaemon(config)

    def handle_signal(signum, frame):
        del signum, frame
        daemon.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    logger.info("=" * 50)
    logger.info("disTensor Node Daemon")
    logger.info("=" * 50)
    logger.info(f"Hub:             {args.hub}")
    logger.info(f"Compute port:    {args.port}")
    logger.info(f"P2P port:        {args.p2p_port}")
    logger.info(f"Device:          {args.device}")
    logger.info(f"Max reconnects:  {args.max_reconnect or 'unlimited'}")
    logger.info("-" * 50)
    daemon.run()
    logger.info("Node daemon stopped.")


if __name__ == "__main__":
    main()
