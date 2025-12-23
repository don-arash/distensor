"""Registry for tracking connected compute nodes."""

import threading
import time

from distensor.hub.config import NodeInfo


class NodeRegistry:
    """Thread-safe registry of compute nodes in the mesh.

    Tracks node registration, heartbeats, and availability.
    """

    def __init__(self, stale_timeout: float = 30.0) -> None:
        """Initialize node registry.

        Args:
            stale_timeout: Seconds before a node is considered stale.
        """
        self._nodes: dict[str, NodeInfo] = {}
        self._lock = threading.RLock()
        self._stale_timeout = stale_timeout

    def register(self, node_id: str, info: NodeInfo) -> None:
        """Register a new node or update existing.

        Args:
            node_id: Unique node identifier.
            info: Node information.
        """
        with self._lock:
            self._nodes[node_id] = info

    def unregister(self, node_id: str) -> bool:
        """Remove a node from the registry.

        Returns:
            True if node was removed, False if not found.
        """
        with self._lock:
            return self._nodes.pop(node_id, None) is not None

    def heartbeat(self, node_id: str) -> bool:
        """Update last heartbeat time for a node.

        Returns:
            True if node exists, False otherwise.
        """
        with self._lock:
            if node_id in self._nodes:
                old = self._nodes[node_id]
                self._nodes[node_id] = NodeInfo(
                    node_id=old.node_id,
                    endpoint=old.endpoint,
                    p2p_endpoint=old.p2p_endpoint,
                    gpu_type=old.gpu_type,
                    gpu_memory_gb=old.gpu_memory_gb,
                    compute_backend=old.compute_backend,
                    region=old.region,
                    status=old.status,
                    last_heartbeat=time.time(),
                    capabilities=old.capabilities,
                )
                return True
            return False

    def update_status(self, node_id: str, status: str) -> bool:
        """Update node status.

        Args:
            node_id: Node identifier.
            status: New status ("idle", "busy", "draining").

        Returns:
            True if node exists, False otherwise.
        """
        with self._lock:
            if node_id in self._nodes:
                old = self._nodes[node_id]
                self._nodes[node_id] = NodeInfo(
                    node_id=old.node_id,
                    endpoint=old.endpoint,
                    p2p_endpoint=old.p2p_endpoint,
                    gpu_type=old.gpu_type,
                    gpu_memory_gb=old.gpu_memory_gb,
                    compute_backend=old.compute_backend,
                    region=old.region,
                    status=status,
                    last_heartbeat=old.last_heartbeat,
                    capabilities=old.capabilities,
                )
                return True
            return False

    def get(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID."""
        with self._lock:
            return self._nodes.get(node_id)

    def get_all(self) -> list[NodeInfo]:
        """Get all registered nodes."""
        with self._lock:
            return list(self._nodes.values())

    def get_available(self) -> list[NodeInfo]:
        """Get nodes that are available for work.

        Returns nodes that:
        - Have recent heartbeat (not stale)
        - Are in "idle" status
        """
        now = time.time()
        with self._lock:
            return [
                node
                for node in self._nodes.values()
                if (now - node.last_heartbeat) < self._stale_timeout and node.status == "idle"
            ]

    def get_by_backend(self, backend: str) -> list[NodeInfo]:
        """Get nodes with a specific compute backend."""
        with self._lock:
            return [node for node in self._nodes.values() if node.compute_backend == backend]

    def count(self) -> int:
        """Get total number of registered nodes."""
        with self._lock:
            return len(self._nodes)

    def count_available(self) -> int:
        """Get number of available nodes."""
        return len(self.get_available())

    def prune_stale(self) -> list[str]:
        """Remove stale nodes and return their IDs.

        Returns:
            List of pruned node IDs.
        """
        now = time.time()
        pruned = []
        with self._lock:
            stale_ids = [
                node_id
                for node_id, node in self._nodes.items()
                if (now - node.last_heartbeat) >= self._stale_timeout
            ]
            for node_id in stale_ids:
                del self._nodes[node_id]
                pruned.append(node_id)
        return pruned
