"""Postgres-backed node registry for production cloud.

This module implements the NodeRegistryInterface using PostgreSQL for durable
storage and Redis for ephemeral heartbeat tracking.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select, update

from distensor.cloud.db.models import Worker
from distensor.hub.config import NodeInfo

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


class PostgresNodeRegistry:
    """Postgres-backed node registry with Redis heartbeat tracking.

    Implements NodeRegistryInterface for production deployments.
    Uses Postgres for durable worker records and Redis for fast heartbeat TTLs.
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
        stale_timeout: float = 30.0,
        provider_id: uuid.UUID | None = None,
    ) -> None:
        """Initialize the Postgres node registry.

        Args:
            session: SQLAlchemy database session.
            redis: Optional Redis client for heartbeat tracking.
            stale_timeout: Seconds before a node is considered stale.
            provider_id: Default provider ID for new registrations.
        """
        self._session = session
        self._redis = redis
        self._stale_timeout = stale_timeout
        self._default_provider_id = provider_id

    def register(self, node_id: str, info: NodeInfo) -> None:
        """Register a new node or update existing.

        Args:
            node_id: Unique node identifier.
            info: Node information.
        """
        # Check if worker exists
        stmt = select(Worker).where(Worker.node_id == node_id)
        existing = self._session.execute(stmt).scalar_one_or_none()

        now = datetime.now(timezone.utc)

        if existing:
            # Update existing worker
            existing.endpoint = info.endpoint
            existing.p2p_endpoint = info.p2p_endpoint
            existing.gpu_type = info.gpu_type
            existing.gpu_memory_gb = info.gpu_memory_gb
            existing.compute_backend = info.compute_backend
            existing.region = info.region
            existing.status = info.status
            existing.capabilities = info.capabilities
            existing.distensor_version = info.distensor_version
            existing.protocol_version = info.protocol_version
            existing.last_heartbeat = now
            existing.is_active = True
        else:
            # Create new worker
            worker = Worker(
                node_id=node_id,
                provider_id=self._default_provider_id or uuid.uuid4(),
                endpoint=info.endpoint,
                p2p_endpoint=info.p2p_endpoint,
                gpu_type=info.gpu_type,
                gpu_memory_gb=info.gpu_memory_gb,
                compute_backend=info.compute_backend,
                region=info.region,
                status=info.status,
                capabilities=info.capabilities,
                distensor_version=info.distensor_version,
                protocol_version=info.protocol_version,
                last_heartbeat=now,
            )
            self._session.add(worker)

        self._session.flush()

        # Update Redis heartbeat
        if self._redis:
            self._redis.set_heartbeat(node_id, int(self._stale_timeout))

        logger.debug(f"Registered node {node_id}")

    def unregister(self, node_id: str) -> bool:
        """Remove a node from the registry.

        Args:
            node_id: Node identifier.

        Returns:
            True if node was removed, False if not found.
        """
        stmt = select(Worker).where(Worker.node_id == node_id)
        worker = self._session.execute(stmt).scalar_one_or_none()

        if worker is None:
            return False

        # Soft delete - mark as inactive
        worker.is_active = False
        self._session.flush()

        # Remove from Redis
        if self._redis:
            self._redis.delete_heartbeat(node_id)

        logger.debug(f"Unregistered node {node_id}")
        return True

    def heartbeat(self, node_id: str) -> bool:
        """Update last heartbeat time for a node.

        Args:
            node_id: Node identifier.

        Returns:
            True if node exists, False otherwise.
        """
        now = datetime.now(timezone.utc)

        stmt = (
            update(Worker)
            .where(Worker.node_id == node_id, Worker.is_active == True)  # noqa: E712
            .values(last_heartbeat=now)
        )
        result = self._session.execute(stmt)
        self._session.flush()

        if result.rowcount > 0:
            # Update Redis TTL
            if self._redis:
                self._redis.set_heartbeat(node_id, int(self._stale_timeout))
            return True

        return False

    def update_status(self, node_id: str, status: str) -> bool:
        """Update node status.

        Args:
            node_id: Node identifier.
            status: New status.

        Returns:
            True if node exists, False otherwise.
        """
        stmt = (
            update(Worker)
            .where(Worker.node_id == node_id, Worker.is_active == True)  # noqa: E712
            .values(status=status)
        )
        result = self._session.execute(stmt)
        self._session.flush()
        return result.rowcount > 0

    def get(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID.

        Args:
            node_id: Node identifier.

        Returns:
            Node info or None if not found.
        """
        stmt = select(Worker).where(
            Worker.node_id == node_id,
            Worker.is_active == True,  # noqa: E712
        )
        worker = self._session.execute(stmt).scalar_one_or_none()

        if worker is None:
            return None

        return self._worker_to_node_info(worker)

    def get_all(self) -> list[NodeInfo]:
        """Get all registered nodes.

        Returns:
            List of all active nodes.
        """
        stmt = select(Worker).where(Worker.is_active == True)  # noqa: E712
        workers = self._session.execute(stmt).scalars().all()
        return [self._worker_to_node_info(w) for w in workers]

    def get_available(self) -> list[NodeInfo]:
        """Get nodes that are available for work.

        Returns:
            List of available nodes (idle and recently heartbeated).
        """
        # First check Redis for alive nodes, then filter by status
        if self._redis:
            alive_node_ids = self._redis.get_alive_nodes()
            if not alive_node_ids:
                return []

            stmt = select(Worker).where(
                Worker.node_id.in_(alive_node_ids),
                Worker.is_active == True,  # noqa: E712
                Worker.status == "idle",
            )
        else:
            # Fallback to database-based staleness check
            cutoff = datetime.now(timezone.utc).timestamp() - self._stale_timeout
            cutoff_dt = datetime.fromtimestamp(cutoff, timezone.utc)

            stmt = select(Worker).where(
                Worker.is_active == True,  # noqa: E712
                Worker.status == "idle",
                Worker.last_heartbeat >= cutoff_dt,
            )

        workers = self._session.execute(stmt).scalars().all()
        return [self._worker_to_node_info(w) for w in workers]

    def get_by_backend(self, backend: str) -> list[NodeInfo]:
        """Get nodes with a specific compute backend.

        Args:
            backend: Compute backend type.

        Returns:
            List of matching nodes.
        """
        stmt = select(Worker).where(
            Worker.is_active == True,  # noqa: E712
            Worker.compute_backend == backend,
        )
        workers = self._session.execute(stmt).scalars().all()
        return [self._worker_to_node_info(w) for w in workers]

    def count(self) -> int:
        """Get total number of registered nodes.

        Returns:
            Node count.
        """
        stmt = select(Worker).where(Worker.is_active == True)  # noqa: E712
        return len(self._session.execute(stmt).scalars().all())

    def count_available(self) -> int:
        """Get number of available nodes.

        Returns:
            Available node count.
        """
        return len(self.get_available())

    def prune_stale(self) -> list[str]:
        """Remove stale nodes and return their IDs.

        Returns:
            List of pruned node IDs.
        """
        pruned: list[str] = []

        if self._redis:
            # Get all active workers and check against Redis
            stmt = select(Worker).where(Worker.is_active == True)  # noqa: E712
            workers = self._session.execute(stmt).scalars().all()

            for worker in workers:
                if not self._redis.is_alive(worker.node_id):
                    worker.is_active = False
                    pruned.append(worker.node_id)
        else:
            # Database-based pruning
            cutoff = datetime.now(timezone.utc).timestamp() - self._stale_timeout
            cutoff_dt = datetime.fromtimestamp(cutoff, timezone.utc)

            stmt = select(Worker).where(
                Worker.is_active == True,  # noqa: E712
                Worker.last_heartbeat < cutoff_dt,
            )
            stale_workers = self._session.execute(stmt).scalars().all()

            for worker in stale_workers:
                worker.is_active = False
                pruned.append(worker.node_id)

        if pruned:
            self._session.flush()
            logger.info(f"Pruned {len(pruned)} stale nodes")

        return pruned

    def _worker_to_node_info(self, worker: Worker) -> NodeInfo:
        """Convert a Worker model to NodeInfo.

        Args:
            worker: Worker database model.

        Returns:
            NodeInfo instance.
        """
        return NodeInfo(
            node_id=worker.node_id,
            endpoint=worker.endpoint,
            p2p_endpoint=worker.p2p_endpoint,
            gpu_type=worker.gpu_type,
            gpu_memory_gb=worker.gpu_memory_gb,
            compute_backend=worker.compute_backend,
            region=worker.region,
            status=worker.status,
            last_heartbeat=(
                worker.last_heartbeat.timestamp() if worker.last_heartbeat else time.time()
            ),
            capabilities=worker.capabilities or {},
            distensor_version=worker.distensor_version,
            protocol_version=worker.protocol_version,
        )
