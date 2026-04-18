"""Hybrid node registry for production deployments.

This registry combines Redis (fast, ephemeral) with Postgres (durable) for
scalable worker management:

- **Redis**: Active worker state (endpoint, status, heartbeat)
  - O(1) lookups for millions of workers
  - TTL-based automatic stale worker cleanup
  - Index sets for fast filtering by region/backend/status

- **Postgres**: Durable records (provider ownership, capabilities, trust)
  - Provider→Worker relationships
  - Trust scores and capability metadata
  - Audit trail and billing data

Flow:
    RegisterNode → Redis (active state) + Postgres (durable record)
    HeartbeatNode → Redis only (fast path)
    GetWorker → Redis (active) joined with Postgres (provider info)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import UUID

import redis as redis_lib
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from distensor.cloud.db.models import Provider, Worker
from distensor.core.exceptions import RegistryPersistenceError
from distensor.hub.config import NodeInfo
from distensor.hub.registry.base import NodeRegistryInterface

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


def _record_persistence_failure(backend: str) -> None:
    """Bump the registry persistence-failure counter for ``backend``.

    Lazy/best-effort: prometheus_client and CloudMetrics are only imported
    inside the call so the registry stays importable in environments where
    the cloud observability stack is not initialized (tests, sandbox).
    """
    try:
        from distensor.cloud.observability.metrics import metrics

        metrics.register_persistence_failures.labels(backend=backend).inc()
    except Exception as exc:  # pragma: no cover - metrics must never mask the real failure
        logger.debug(f"register persistence-failure metric not recorded: {exc}")


class HybridNodeRegistry(NodeRegistryInterface):
    """Hybrid Redis + Postgres node registry for production.

    Implements NodeRegistryInterface with Redis for hot path operations
    and Postgres for durable state.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session],
        redis: RedisClient,
        stale_timeout: float = 30.0,
        default_provider_id: UUID | None = None,
    ) -> None:
        """Initialize the hybrid registry.

        Args:
            session_factory: Callable that returns a new SQLAlchemy Session.
            redis: Redis client for active state.
            stale_timeout: Seconds before a node is considered stale.
            default_provider_id: Default provider for new registrations.
        """
        self._session_factory = session_factory
        self._redis = redis
        self._stale_timeout = int(stale_timeout)
        self._default_provider_id = default_provider_id

    def register(
        self,
        node_id: str,
        info: NodeInfo,
        provider_id_override: str | UUID | None = None,
    ) -> None:
        """Register a new node or update existing.

        Writes to both Redis (active state) and Postgres (durable record).

        Args:
            node_id: Unique node identifier.
            info: Node information.
            provider_id_override: Provider UUID extracted from the worker's
                gRPC auth context (set by the hub when a provider API key
                is presented). When provided, takes precedence over the
                ``__default_provider__`` fallback so workers are correctly
                attributed to the registering provider account.
        """
        now = datetime.now(timezone.utc)

        # 1. Write to Redis (active state)
        try:
            self._redis.set_worker(
                node_id=node_id,
                endpoint=info.endpoint,
                p2p_endpoint=info.p2p_endpoint,
                status=info.status,
                region=info.region,
                compute_backend=info.compute_backend,
                gpu_type=info.gpu_type,
                gpu_memory_gb=info.gpu_memory_gb,
                distensor_version=info.distensor_version,
                protocol_version=info.protocol_version,
                heartbeat_ttl=self._stale_timeout,
            )
        except redis_lib.RedisError as err:
            # Bubble up as a structured domain exception so MeshService can
            # translate to gRPC UNAVAILABLE instead of the raw driver error
            # surfacing as StatusCode.UNKNOWN. See GitHub #33.
            _record_persistence_failure("redis")
            logger.error(f"Redis register failed for {node_id}: {err}")
            raise RegistryPersistenceError(
                f"Redis write failed for {node_id}: {err}", backend="redis"
            ) from err

        # 2. Write to Postgres (durable record)
        try:
            with self._session_factory() as session:
                stmt = select(Worker).where(Worker.node_id == node_id)
                existing = session.execute(stmt).scalar_one_or_none()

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
                    if provider_id_override is not None:
                        if isinstance(provider_id_override, UUID):
                            provider_id = provider_id_override
                        else:
                            try:
                                provider_id = UUID(str(provider_id_override))
                            except ValueError:
                                # Malformed provider id from auth context —
                                # fall back to the default provider rather
                                # than tearing down the entire registration.
                                logger.warning(
                                    f"Invalid provider_id_override "
                                    f"{provider_id_override!r} for {node_id}; "
                                    "falling back to default provider"
                                )
                                provider_id = (
                                    self._default_provider_id
                                    or self._get_or_create_default_provider(session)
                                )
                    else:
                        provider_id = self._default_provider_id
                        if provider_id is None:
                            provider_id = self._get_or_create_default_provider(session)

                    session.add(
                        Worker(
                            node_id=node_id,
                            provider_id=provider_id,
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
                    )

                session.commit()
                logger.debug(f"Registered node {node_id} (Redis + Postgres)")
        except SQLAlchemyError as err:
            # Postgres is the durable side and AllocationService queries it;
            # letting a Postgres failure pass silently while Redis has the
            # record leaves the registry permanently desynchronized (workers
            # visible over the heartbeat path but unallocatable). Roll back
            # the Redis write best-effort and propagate as a structured
            # domain exception so MeshService can return UNAVAILABLE instead
            # of letting SQLAlchemyError escape as UNKNOWN. See GitHub #33.
            _record_persistence_failure("postgres")
            try:
                self._redis.delete_worker(node_id)
            except Exception as cleanup_err:
                logger.error(
                    "Failed to roll back Redis after Postgres register failed "
                    "for %s: %s. Redis and Postgres may be inconsistent; "
                    "manual reconciliation required.",
                    node_id,
                    cleanup_err,
                )
            logger.error(f"Postgres register failed for {node_id}; Redis rolled back")
            raise RegistryPersistenceError(
                f"Postgres write failed for {node_id}: {err}", backend="postgres"
            ) from err

    def unregister(self, node_id: str) -> bool:
        """Remove a node from the registry.

        Args:
            node_id: Node identifier.

        Returns:
            True if node was removed, False if not found.
        """
        # 1. Remove from Redis
        redis_deleted = self._redis.delete_worker(node_id)

        # 2. Soft-delete in Postgres
        postgres_deleted = False
        try:
            with self._session_factory() as session:
                stmt = select(Worker).where(Worker.node_id == node_id)
                worker = session.execute(stmt).scalar_one_or_none()
                if worker:
                    worker.is_active = False
                    session.commit()
                    postgres_deleted = True
        except SQLAlchemyError as e:
            logger.warning(f"Postgres unregister failed for {node_id}: {e}")

        if redis_deleted or postgres_deleted:
            logger.debug(f"Unregistered node {node_id}")
            return True
        return False

    def heartbeat(self, node_id: str) -> bool:
        """Update last heartbeat time for a node.

        Fast path - only updates Redis. Postgres heartbeat is updated
        periodically via background sync.

        Args:
            node_id: Node identifier.

        Returns:
            True if node exists, False otherwise.
        """
        return self._redis.update_worker_heartbeat(node_id, self._stale_timeout)

    def update_status(self, node_id: str, status: str) -> bool:
        """Update node status.

        Updates both Redis and Postgres.

        Args:
            node_id: Node identifier.
            status: New status ("idle", "busy", "draining").

        Returns:
            True if node exists, False otherwise.
        """
        # 1. Update Redis
        redis_ok = self._redis.update_worker_status(node_id, status)
        if not redis_ok:
            return False

        # 2. Best-effort Postgres update (do not fail heartbeat path)
        try:
            with self._session_factory() as session:
                stmt = select(Worker).where(Worker.node_id == node_id)
                worker = session.execute(stmt).scalar_one_or_none()
                if worker:
                    worker.status = status
                    session.commit()
        except SQLAlchemyError as e:
            logger.warning(f"Postgres status update failed for {node_id}: {e}")
        return True

    def get(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID.

        Reads from Redis (fast) and enriches with Postgres data if needed.

        Args:
            node_id: Node identifier.

        Returns:
            Node info or None if not found.
        """
        # Read from Redis
        redis_data = self._redis.get_worker(node_id)
        if not redis_data:
            return None

        return NodeInfo(
            node_id=redis_data["node_id"],
            endpoint=redis_data["endpoint"],
            p2p_endpoint=redis_data["p2p_endpoint"],
            gpu_type=redis_data["gpu_type"],
            gpu_memory_gb=redis_data["gpu_memory_gb"],
            compute_backend=redis_data["compute_backend"],
            region=redis_data["region"],
            status=redis_data["status"],
            last_heartbeat=redis_data["last_heartbeat"],
            distensor_version=redis_data["distensor_version"],
            protocol_version=redis_data["protocol_version"],
        )

    def get_all(self) -> list[NodeInfo]:
        """Get all registered nodes.

        Returns:
            List of all active nodes.
        """
        redis_workers = self._redis.get_all_workers()
        return [self._redis_to_node_info(w) for w in redis_workers]

    def get_available(self) -> list[NodeInfo]:
        """Get nodes that are available for work.

        Returns nodes that are idle and have recent heartbeat.

        Returns:
            List of available nodes.
        """
        redis_workers = self._redis.get_available_workers()
        return [self._redis_to_node_info(w) for w in redis_workers]

    def get_by_backend(self, backend: str) -> list[NodeInfo]:
        """Get nodes with a specific compute backend.

        Args:
            backend: Compute backend type.

        Returns:
            List of matching nodes.
        """
        node_ids = self._redis.get_workers_by_backend(backend)
        workers = []
        for node_id in node_ids:
            redis_data = self._redis.get_worker(node_id)
            if redis_data:
                workers.append(self._redis_to_node_info(redis_data))
        return workers

    def count(self) -> int:
        """Get total number of registered nodes.

        Returns:
            Node count.
        """
        return self._redis.get_active_worker_count()

    def count_available(self) -> int:
        """Get number of available nodes.

        Returns:
            Available node count.
        """
        return len(self.get_available())

    def prune_stale(self) -> list[str]:
        """Remove stale nodes and return their IDs.

        Redis handles this automatically via TTL on heartbeat keys.
        This method cleans up the workers:active set and Postgres.

        Returns:
            List of pruned node IDs.
        """
        pruned: list[str] = []

        # Get all registered workers
        active_ids = self._redis.get_active_worker_ids()

        if not active_ids:
            return pruned

        stale_ids = [node_id for node_id in active_ids if not self._redis.is_alive(node_id)]
        if not stale_ids:
            return pruned

        for node_id in stale_ids:
            self._redis.delete_worker(node_id)
            pruned.append(node_id)

        try:
            with self._session_factory() as session:
                for node_id in stale_ids:
                    stmt = select(Worker).where(Worker.node_id == node_id)
                    worker = session.execute(stmt).scalar_one_or_none()
                    if worker:
                        worker.is_active = False
                session.commit()
        except SQLAlchemyError as e:
            logger.warning(f"Postgres stale prune update failed: {e}")

        logger.info(f"Pruned {len(pruned)} stale nodes")

        return pruned

    def _redis_to_node_info(self, redis_data: dict) -> NodeInfo:
        """Convert Redis worker data to NodeInfo.

        Args:
            redis_data: Worker data from Redis.

        Returns:
            NodeInfo instance.
        """
        return NodeInfo(
            node_id=redis_data["node_id"],
            endpoint=redis_data["endpoint"],
            p2p_endpoint=redis_data["p2p_endpoint"],
            gpu_type=redis_data["gpu_type"],
            gpu_memory_gb=redis_data["gpu_memory_gb"],
            compute_backend=redis_data["compute_backend"],
            region=redis_data["region"],
            status=redis_data["status"],
            last_heartbeat=redis_data["last_heartbeat"],
            distensor_version=redis_data["distensor_version"],
            protocol_version=redis_data["protocol_version"],
        )

    def _get_or_create_default_provider(self, session: Session) -> UUID:
        """Get or create a default provider for orphan workers.

        In production, workers should always have a provider via the
        registration flow. This is a fallback for development/testing.

        Returns:
            Default provider UUID.
        """
        default_email = "default@distensor.local"
        stmt = select(Provider).where(Provider.email == default_email)
        provider = session.execute(stmt).scalar_one_or_none()
        if provider:
            return provider.id

        provider = Provider(
            name="__default_provider__",
            email=default_email,
        )
        session.add(provider)
        try:
            session.flush()
            logger.warning(f"Created default provider: {provider.id}")
            return provider.id
        except IntegrityError:
            # Another thread/process won the race; reset and fetch existing.
            session.rollback()
            existing = session.execute(stmt).scalar_one_or_none()
            if existing is None:
                raise
            return existing.id
