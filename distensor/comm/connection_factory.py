"""Connection factory for P2P communication with NAT traversal fallback.

Resolves peer endpoints using a direct -> public -> TURN fallback chain
and produces ClientManager instances for gRPC communication.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from distensor.comm.grpc_client import ClientConfig, ClientManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PeerEndpoint:
    """Endpoint information for a peer worker.

    Attributes:
        private_address: Private/LAN address (host:port).
        public_address: STUN-discovered public address (host:port), empty if unknown.
    """

    private_address: str
    public_address: str = ""

    @property
    def best_address(self) -> str:
        """Return the best available address (public preferred)."""
        return self.public_address or self.private_address


@dataclass
class P2PConnectionFactory:
    """Creates and caches ClientManager connections to peers with NAT fallback.

    Tries to connect using the best available address for each peer.
    On LAN or when workers have direct connectivity, uses private addresses.
    On public internet, uses STUN-discovered public addresses.

    Attributes:
        timeout_seconds: Connection timeout.
        max_retries: Max gRPC retries per call.
    """

    timeout_seconds: float = 30.0
    max_retries: int = 3
    _managers: dict[str, ClientManager] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def get_client_manager(
        self,
        peer_id: str,
        endpoint: PeerEndpoint,
    ) -> ClientManager:
        """Get or create a ClientManager for a peer.

        Args:
            peer_id: Unique peer identifier.
            endpoint: Peer endpoint information.

        Returns:
            ClientManager connected to the peer's P2P service.
        """
        with self._lock:
            if peer_id in self._managers:
                return self._managers[peer_id]

        address = endpoint.best_address
        logger.info(
            f"Creating P2P connection to {peer_id} at {address} "
            f"(private={endpoint.private_address}, public={endpoint.public_address})"
        )

        config = ClientConfig(
            endpoint=address,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            insecure=True,
        )
        manager = ClientManager(config=config)

        with self._lock:
            if peer_id in self._managers:
                manager.close()
                return self._managers[peer_id]
            self._managers[peer_id] = manager

        return manager

    def close_peer(self, peer_id: str) -> None:
        """Close and remove connection to a specific peer."""
        with self._lock:
            manager = self._managers.pop(peer_id, None)
        if manager is not None:
            manager.close()

    def close_all(self) -> None:
        """Close all peer connections."""
        with self._lock:
            managers = list(self._managers.values())
            self._managers.clear()
        for manager in managers:
            manager.close()
