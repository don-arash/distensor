"""Node connection management for the hub."""

import logging
import threading

from distensor.comm.grpc_client import ClientConfig, ClientManager
from distensor.comm.security import Credentials, TLSConfig
from distensor.hub.config import NodeInfo

logger = logging.getLogger(__name__)


class NodeConnectionPool:
    """Pool of gRPC client connections to compute nodes.

    Manages ClientManager instances for communicating with registered nodes.
    Connections are created lazily and cached for reuse.

    Example:
        pool = NodeConnectionPool()
        pool.register(NodeInfo(node_id="node1", endpoint="localhost:50060"))

        # Get a client manager for the node
        client = pool.get_client("node1")
        response = client.worker.heartbeat(HeartbeatRequest())

        # Clean up
        pool.close()
    """

    def __init__(
        self,
        tls_config: TLSConfig | None = None,
        credentials: Credentials | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        """Initialize the connection pool.

        Args:
            tls_config: TLS configuration for secure connections to nodes.
            credentials: API credentials for node authentication.
            timeout_seconds: Default timeout for RPC calls.
            max_retries: Default max retries for RPC calls.
        """
        self._tls_config = tls_config
        self._credentials = credentials
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._nodes: dict[str, NodeInfo] = {}
        self._clients: dict[str, ClientManager] = {}
        self._lock = threading.RLock()

    def register(self, node: NodeInfo) -> None:
        """Register a node in the pool.

        Args:
            node: Node information including endpoint.
        """
        with self._lock:
            self._nodes[node.node_id] = node

    def unregister(self, node_id: str) -> bool:
        """Unregister a node and close its connection.

        Args:
            node_id: Node identifier.

        Returns:
            True if node was unregistered, False if not found.
        """
        with self._lock:
            if node_id not in self._nodes:
                return False
            del self._nodes[node_id]
            if node_id in self._clients:
                self._clients[node_id].close()
                del self._clients[node_id]
            return True

    def get_client(self, node_id: str) -> ClientManager | None:
        """Get a ClientManager for a node, creating one if needed.

        Args:
            node_id: Node identifier.

        Returns:
            ClientManager for the node, or None if node not registered.
        """
        with self._lock:
            if node_id not in self._nodes:
                return None

            if node_id not in self._clients:
                node = self._nodes[node_id]
                config = ClientConfig(
                    endpoint=node.endpoint,
                    timeout_seconds=self._timeout_seconds,
                    max_retries=self._max_retries,
                    tls_config=self._tls_config,
                    insecure=self._tls_config is None,
                )
                self._clients[node_id] = ClientManager(
                    config=config,
                    credentials=self._credentials,
                )
                logger.debug(f"Created client for node {node_id} at {node.endpoint}")

            return self._clients[node_id]

    def get_all_clients(self) -> dict[str, ClientManager]:
        """Get ClientManagers for all registered nodes.

        Returns:
            Dict mapping node_id to ClientManager.
        """
        with self._lock:
            for node_id in self._nodes:
                if node_id not in self._clients:
                    self.get_client(node_id)
            return dict(self._clients)

    def get_node(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID."""
        with self._lock:
            return self._nodes.get(node_id)

    def list_nodes(self) -> list[NodeInfo]:
        """List all registered nodes."""
        with self._lock:
            return list(self._nodes.values())

    def close(self) -> None:
        """Close all connections."""
        with self._lock:
            for client in self._clients.values():
                client.close()
            self._clients.clear()

    def close_client(self, node_id: str) -> bool:
        """Close connection to a specific node.

        Args:
            node_id: Node identifier.

        Returns:
            True if connection was closed, False if not found.
        """
        with self._lock:
            if node_id not in self._clients:
                return False
            self._clients[node_id].close()
            del self._clients[node_id]
            return True
