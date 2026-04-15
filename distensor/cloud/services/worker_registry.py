"""Worker registry service for disTensor cloud.

Provides READ access to worker state for the Cloud HTTP API (dashboards, SDK).

IMPORTANT: Worker registration and heartbeats are handled exclusively by the Hub
gRPC service (distensor.hub.services.mesh.MeshService). The Hub writes to the
database via PostgresNodeRegistry (distensor.cloud.registry.nodes). This service
reads that data for API responses.

Separation of concerns:
- Hub (gRPC): Single source of truth for worker state. Handles RegisterNode,
  HeartbeatNode, version validation, and writes to Postgres/Redis.
- Cloud API (HTTP): Read-only projection for dashboards. Providers can view
  their workers and remove them (soft delete).

The write methods in this service are preserved for:
- unregister_worker: Provider-initiated removal via DELETE /workers/{id}
- update_trust_score: Internal trust system updates
- update_status: Admin operations

The register_worker and heartbeat methods are DEPRECATED and should not be
called from HTTP endpoints. They exist only for backwards compatibility.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import Provider, Worker

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


@dataclass
class WorkerConstraints:
    """Constraints for worker selection.

    Example:
        >>> from distensor.cloud.services.worker_registry import WorkerConstraints
        >>> constraints = WorkerConstraints(min_gpu_memory_gb=40.0, limit=10)
        >>> constraints.limit
        10
    """

    compute_backends: list[str] | None = None
    min_gpu_memory_gb: float | None = None
    regions: list[str] | None = None
    min_trust_score: float | None = None
    exclude_worker_ids: list[str] | None = None
    limit: int | None = None


@dataclass
class WorkerInfo:
    """Worker information for API responses.

    Example:
        >>> from distensor.cloud.services.worker_registry import WorkerInfo
        >>> info = WorkerInfo(
        ...     id="worker-1",
        ...     node_id="node-1",
        ...     provider_id="provider-1",
        ...     endpoint="localhost:50060",
        ...     p2p_endpoint="localhost:50061",
        ...     gpu_type="A100",
        ...     gpu_memory_gb=80.0,
        ...     compute_backend="cuda",
        ...     region="us-east",
        ...     status="idle",
        ...     trust_score=0.9,
        ...     distensor_version="1.0.0",
        ...     is_alive=True,
        ...     capabilities={},
        ... )
        >>> info.node_id
        'node-1'
    """

    id: str
    node_id: str
    provider_id: str
    endpoint: str
    p2p_endpoint: str
    gpu_type: str
    gpu_memory_gb: float
    compute_backend: str
    region: str
    status: str
    trust_score: float
    distensor_version: str
    is_alive: bool
    capabilities: dict


class WorkerRegistryService:
    """Service for worker registration and health tracking.

    Manages durable worker records in Postgres and ephemeral heartbeats in Redis.

    Example:
        >>> from sqlalchemy import create_engine
        >>> from sqlalchemy.orm import sessionmaker
        >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
        >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
        >>> Session = sessionmaker(bind=engine)
        >>> service = WorkerRegistryService(Session())
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
        heartbeat_ttl: int = 30,
    ) -> None:
        """Initialize the worker registry service.

        Args:
            session: Database session.
            redis: Optional Redis client for heartbeats.
            heartbeat_ttl: Heartbeat TTL in seconds.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
        """
        self._session = session
        self._redis = redis
        self._heartbeat_ttl = heartbeat_ttl

    def register_worker(
        self,
        provider_id: str,
        node_id: str,
        endpoint: str,
        p2p_endpoint: str = "",
        gpu_type: str = "unknown",
        gpu_memory_gb: float = 0.0,
        compute_backend: str = "cpu",
        region: str = "unknown",
        capabilities: dict | None = None,
        distensor_version: str = "",
        protocol_version: int = 0,
    ) -> Worker:
        """Register a new worker or update existing.

        DEPRECATED: Workers should register via Hub gRPC (MeshService.RegisterNode).
        The Hub performs version validation and is the single source of truth.
        This method is preserved for backwards compatibility only.

        Args:
            provider_id: Provider ID.
            node_id: Unique node identifier.
            endpoint: gRPC endpoint.
            p2p_endpoint: P2P endpoint.
            gpu_type: GPU type.
            gpu_memory_gb: GPU memory.
            compute_backend: Compute backend.
            region: Geographic region.
            capabilities: Capability flags.
            distensor_version: Package version.
            protocol_version: Protocol version.

        Returns:
            Worker record.

        Raises:
            ValueError: If provider not found.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> worker = service.register_worker(
            ...     provider_id="6f1f8b2e-9b3d-4c19-9b4d-5a1f2a3b4c5d",
            ...     node_id="node-1",
            ...     endpoint="localhost:50060",
            ... )
        """
        provider_uuid = uuid.UUID(provider_id)

        # Verify provider exists
        stmt = select(Provider).where(Provider.id == provider_uuid)
        provider = self._session.execute(stmt).scalar_one_or_none()
        if not provider:
            raise ValueError(f"Provider not found: {provider_id}")

        now = datetime.now(timezone.utc)

        # Check if worker exists
        stmt = select(Worker).where(Worker.node_id == node_id)
        existing = self._session.execute(stmt).scalar_one_or_none()

        if existing:
            # Update existing
            existing.provider_id = provider_uuid
            existing.endpoint = endpoint
            existing.p2p_endpoint = p2p_endpoint
            existing.gpu_type = gpu_type
            existing.gpu_memory_gb = gpu_memory_gb
            existing.compute_backend = compute_backend
            existing.region = region
            existing.capabilities = capabilities or {}
            existing.distensor_version = distensor_version
            existing.protocol_version = protocol_version
            existing.last_heartbeat = now
            existing.is_active = True
            worker = existing
        else:
            # Create new
            worker = Worker(
                node_id=node_id,
                provider_id=provider_uuid,
                endpoint=endpoint,
                p2p_endpoint=p2p_endpoint,
                gpu_type=gpu_type,
                gpu_memory_gb=gpu_memory_gb,
                compute_backend=compute_backend,
                region=region,
                capabilities=capabilities or {},
                distensor_version=distensor_version,
                protocol_version=protocol_version,
                last_heartbeat=now,
            )
            self._session.add(worker)

        self._session.flush()

        # Set heartbeat in Redis
        if self._redis:
            self._redis.set_heartbeat(node_id, self._heartbeat_ttl)

        logger.info(f"Registered worker {node_id} for provider {provider_id}")
        return worker

    def heartbeat(self, node_id: str, status: str | None = None) -> bool:
        """Update worker heartbeat.

        DEPRECATED: Heartbeats should go through Hub gRPC (MeshService.HeartbeatNode).
        The Hub updates both in-memory state and Postgres/Redis. This method is
        preserved for backwards compatibility only.

        Args:
            node_id: Worker node ID.
            status: Optional new status.

        Returns:
            True if worker exists.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> ok = service.heartbeat("node-1", status="idle")
        """
        now = datetime.now(timezone.utc)

        stmt = select(Worker).where(
            Worker.node_id == node_id,
            Worker.is_active == True,  # noqa: E712
        )
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return False

        worker.last_heartbeat = now
        if status:
            worker.status = status

        self._session.flush()

        # Update Redis TTL
        if self._redis:
            self._redis.set_heartbeat(node_id, self._heartbeat_ttl)

        return True

    def unregister_worker(self, node_id: str) -> bool:
        """Unregister a worker.

        Args:
            node_id: Worker node ID.

        Returns:
            True if unregistered.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> removed = service.unregister_worker("node-1")
        """
        stmt = select(Worker).where(Worker.node_id == node_id)
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return False

        worker.is_active = False
        self._session.flush()

        if self._redis:
            self._redis.delete_heartbeat(node_id)

        logger.info(f"Unregistered worker {node_id}")
        return True

    def get_worker(self, node_id: str) -> WorkerInfo | None:
        """Get worker by node ID.

        Args:
            node_id: Worker node ID.

        Returns:
            WorkerInfo or None.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> worker = service.get_worker("node-1")
        """
        stmt = select(Worker).where(
            Worker.node_id == node_id,
            Worker.is_active == True,  # noqa: E712
        )
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return None

        return self._to_worker_info(worker)

    def get_available(self, constraints: WorkerConstraints | None = None) -> list[WorkerInfo]:
        """Get available workers matching constraints.

        Args:
            constraints: Optional selection constraints.

        Returns:
            List of available workers.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import (
            ...     WorkerConstraints,
            ...     WorkerRegistryService,
            ... )
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> workers = service.get_available(WorkerConstraints(limit=5))
        """
        stmt = select(Worker).where(
            Worker.is_active == True,  # noqa: E712
            Worker.status == "idle",
        )

        if constraints:
            if constraints.compute_backends:
                stmt = stmt.where(Worker.compute_backend.in_(constraints.compute_backends))
            if constraints.min_gpu_memory_gb:
                stmt = stmt.where(Worker.gpu_memory_gb >= constraints.min_gpu_memory_gb)
            if constraints.regions:
                stmt = stmt.where(Worker.region.in_(constraints.regions))
            if constraints.min_trust_score:
                stmt = stmt.where(Worker.trust_score >= constraints.min_trust_score)
            if constraints.exclude_worker_ids:
                stmt = stmt.where(Worker.node_id.notin_(constraints.exclude_worker_ids))
            if constraints.limit:
                stmt = stmt.limit(constraints.limit)

        workers = self._session.execute(stmt).scalars().all()

        # Filter by Redis liveness
        if self._redis:
            alive_ids = set(self._redis.get_alive_nodes())
            workers = [w for w in workers if w.node_id in alive_ids]

        return [self._to_worker_info(w) for w in workers]

    def list_by_provider(self, provider_id: str) -> list[WorkerInfo]:
        """List workers for a provider.

        Args:
            provider_id: Provider ID.

        Returns:
            List of workers.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> workers = service.list_by_provider("provider-1")
        """
        provider_uuid = uuid.UUID(provider_id)

        stmt = select(Worker).where(
            Worker.provider_id == provider_uuid,
            Worker.is_active == True,  # noqa: E712
        )
        workers = self._session.execute(stmt).scalars().all()
        return [self._to_worker_info(w) for w in workers]

    def update_trust_score(self, node_id: str, delta: float) -> float | None:
        """Update worker trust score.

        Args:
            node_id: Worker node ID.
            delta: Trust score change (+/-).

        Returns:
            New trust score or None if not found.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> score = service.update_trust_score("node-1", delta=0.05)
        """
        stmt = select(Worker).where(Worker.node_id == node_id)
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return None

        # Clamp to [0, 1]
        new_score = max(0.0, min(1.0, worker.trust_score + delta))
        worker.trust_score = new_score
        self._session.flush()

        logger.info(f"Updated trust score for {node_id}: {new_score:.2f}")
        return new_score

    def update_status(self, node_id: str, status: str) -> bool:
        """Update worker status.

        Args:
            node_id: Worker node ID.
            status: New status.

        Returns:
            True if updated.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.worker_registry import WorkerRegistryService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = WorkerRegistryService(Session())
            >>> ok = service.update_status("node-1", status="draining")
        """
        stmt = select(Worker).where(Worker.node_id == node_id)
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return False

        worker.status = status
        self._session.flush()
        return True

    def _to_worker_info(self, worker: Worker) -> WorkerInfo:
        """Convert Worker model to WorkerInfo.

        Combines Postgres (durable: provider_id, trust_score, capabilities) with
        Redis (ephemeral: status, endpoint, is_alive) for the most accurate view.

        Args:
            worker: Worker model from Postgres.

        Returns:
            WorkerInfo with combined data.
        """
        # Default to Postgres values
        endpoint = worker.endpoint
        p2p_endpoint = worker.p2p_endpoint
        status = worker.status
        is_alive = True

        # Enrich with Redis data if available (more up-to-date for ephemeral state)
        if self._redis:
            is_alive = self._redis.is_alive(worker.node_id)
            redis_data = self._redis.get_worker(worker.node_id)
            if redis_data:
                # Use Redis values for hot fields (updated by Hub on heartbeat)
                endpoint = redis_data.get("endpoint", endpoint)
                p2p_endpoint = redis_data.get("p2p_endpoint", p2p_endpoint)
                status = redis_data.get("status", status)

        return WorkerInfo(
            id=str(worker.id),
            node_id=worker.node_id,
            provider_id=str(worker.provider_id),
            endpoint=endpoint,
            p2p_endpoint=p2p_endpoint,
            gpu_type=worker.gpu_type,
            gpu_memory_gb=worker.gpu_memory_gb,
            compute_backend=worker.compute_backend,
            region=worker.region,
            status=status,
            trust_score=worker.trust_score,
            distensor_version=worker.distensor_version,
            is_alive=is_alive,
            capabilities=worker.capabilities or {},
        )
