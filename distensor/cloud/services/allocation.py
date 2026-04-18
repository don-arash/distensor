"""Allocation service for disTensor cloud.

Handles marketplace matchmaking and worker leasing.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import Allocation, AllocationStatus, Run, Worker
from distensor.core.exceptions import InvalidTopologyError
from distensor.core.topology import decompose_rank

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


@dataclass
class AllocationConstraints:
    """Constraints for worker allocation.

    Parallelism degrees (``data_parallel``, ``tensor_parallel``,
    ``pipeline_parallel``) are required when ``worker_count > 1`` so the
    allocator can assign ranks correctly. Their product MUST equal
    ``worker_count``; ``AllocationService.request_allocation`` raises
    ``InvalidTopologyError`` otherwise (ADR-0007).

    Example:
        >>> from distensor.cloud.services.allocation import AllocationConstraints
        >>> constraints = AllocationConstraints(
        ...     worker_count=4,
        ...     data_parallel=2,
        ...     tensor_parallel=2,
        ...     min_gpu_memory_gb=40.0,
        ... )
        >>> constraints.worker_count
        4
    """

    compute_backends: list[str] | None = None
    min_gpu_memory_gb: float | None = None
    regions: list[str] | None = None
    min_trust_score: float = 0.5
    worker_count: int = 1
    data_parallel: int = 1
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    lease_duration_seconds: int = 3600


@dataclass
class AllocationInfo:
    """Allocation information for API responses.

    Example:
        >>> from distensor.cloud.services.allocation import AllocationInfo
        >>> info = AllocationInfo(
        ...     id="alloc-1",
        ...     run_id="run-1",
        ...     worker_id="worker-1",
        ...     node_id="node-1",
        ...     endpoint="localhost:50060",
        ...     p2p_endpoint="localhost:50061",
        ...     status="PENDING",
        ...     lease_expires_at=1700000000.0,
        ...     role="worker",
        ...     dp_rank=0,
        ...     tp_rank=0,
        ...     pp_rank=0,
        ... )
        >>> info.status
        'PENDING'
    """

    id: str
    run_id: str
    worker_id: str
    node_id: str
    endpoint: str
    p2p_endpoint: str
    status: str
    lease_expires_at: float
    role: str
    dp_rank: int
    tp_rank: int
    pp_rank: int


class AllocationService:
    """Service for marketplace matchmaking and leasing.

    Allocates workers to runs based on constraints, manages leases,
    and handles drain/evict policies.

    Example:
        >>> from sqlalchemy import create_engine
        >>> from sqlalchemy.orm import sessionmaker
        >>> from distensor.cloud.services.allocation import AllocationService
        >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
        >>> Session = sessionmaker(bind=engine)
        >>> service = AllocationService(Session())
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
        default_lease_ttl: int = 3600,
    ) -> None:
        """Initialize the allocation service.

        Args:
            session: Database session.
            redis: Optional Redis client for lease management.
            default_lease_ttl: Default lease TTL in seconds.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
        """
        self._session = session
        self._redis = redis
        self._default_lease_ttl = default_lease_ttl

    def request_allocation(
        self,
        run_id: str,
        constraints: AllocationConstraints,
    ) -> list[AllocationInfo]:
        """Request worker allocation for a run.

        Args:
            run_id: Run ID.
            constraints: Allocation constraints.

        Returns:
            List of allocations.

        Raises:
            ValueError: If run not found or insufficient workers.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import (
            ...     AllocationConstraints,
            ...     AllocationService,
            ... )
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> constraints = AllocationConstraints(worker_count=1)
            >>> allocations = service.request_allocation("run-1", constraints)
        """
        # Topology validation (ADR-0007): degrees must multiply to worker_count.
        dp = constraints.data_parallel
        tp = constraints.tensor_parallel
        pp = constraints.pipeline_parallel
        if dp * tp * pp != constraints.worker_count:
            raise InvalidTopologyError(
                f"data_parallel*tensor_parallel*pipeline_parallel "
                f"({dp}*{tp}*{pp}={dp * tp * pp}) must equal "
                f"worker_count ({constraints.worker_count})",
                {
                    "data_parallel": dp,
                    "tensor_parallel": tp,
                    "pipeline_parallel": pp,
                    "worker_count": constraints.worker_count,
                },
            )

        run_uuid = uuid.UUID(run_id)

        # Verify run exists
        stmt = select(Run).where(Run.id == run_uuid)
        run = self._session.execute(stmt).scalar_one_or_none()
        if not run:
            raise ValueError(f"Run not found: {run_id}")

        # Find available workers
        stmt = select(Worker).where(
            Worker.is_active == True,  # noqa: E712
            Worker.status == "idle",
            Worker.trust_score >= constraints.min_trust_score,
        )

        if constraints.compute_backends:
            stmt = stmt.where(Worker.compute_backend.in_(constraints.compute_backends))
        if constraints.min_gpu_memory_gb:
            stmt = stmt.where(Worker.gpu_memory_gb >= constraints.min_gpu_memory_gb)
        if constraints.regions:
            stmt = stmt.where(Worker.region.in_(constraints.regions))

        stmt = stmt.limit(constraints.worker_count)
        workers = list(self._session.execute(stmt).scalars().all())

        if len(workers) < constraints.worker_count:
            raise ValueError(
                f"Insufficient workers: need {constraints.worker_count}, found {len(workers)}"
            )

        # Deterministic placement: sort by (region, gpu_type, node_id) before
        # decomposition so reruns on the same pool assign the same ranks and
        # TP groups are co-located by region/GPU homogeneity (ADR-0007 §3).
        workers.sort(key=lambda w: (w.region, w.gpu_type, w.node_id))

        # Create allocations
        lease_duration = constraints.lease_duration_seconds or self._default_lease_ttl
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=lease_duration)

        allocations: list[AllocationInfo] = []

        for i, worker in enumerate(workers):
            dp_rank, pp_rank, tp_rank, _sp = decompose_rank(i, dp=dp, tp=tp, pp=pp)
            allocation = Allocation(
                run_id=run_uuid,
                worker_id=worker.id,
                status=AllocationStatus.PENDING,
                lease_expires_at=expires_at,
                role="worker",
                dp_rank=dp_rank,
                tp_rank=tp_rank,
                pp_rank=pp_rank,
            )
            self._session.add(allocation)

            # Mark worker as busy
            worker.status = "busy"

        self._session.flush()

        # Create Redis leases
        if self._redis:
            for allocation in self._session.execute(
                select(Allocation).where(Allocation.run_id == run_uuid)
            ).scalars():
                worker = self._session.execute(
                    select(Worker).where(Worker.id == allocation.worker_id)
                ).scalar_one()
                self._redis.acquire_lease(run_id, worker.node_id, lease_duration)

        # Build response
        for allocation in self._session.execute(
            select(Allocation).where(
                Allocation.run_id == run_uuid,
                Allocation.status == AllocationStatus.PENDING,
            )
        ).scalars():
            worker = self._session.execute(
                select(Worker).where(Worker.id == allocation.worker_id)
            ).scalar_one()
            allocations.append(self._to_allocation_info(allocation, worker))

        logger.info(f"Created {len(allocations)} allocations for run {run_id}")
        return allocations

    def claim_allocation(self, allocation_id: str, worker_id: str) -> bool:
        """Claim an allocation.

        Args:
            allocation_id: Allocation ID.
            worker_id: Worker node ID claiming the allocation.

        Returns:
            True if claimed successfully.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> claimed = service.claim_allocation("alloc-1", "node-1")
        """
        alloc_uuid = uuid.UUID(allocation_id)

        stmt = select(Allocation).where(
            Allocation.id == alloc_uuid,
            Allocation.status == AllocationStatus.PENDING,
        )
        allocation = self._session.execute(stmt).scalar_one_or_none()

        if not allocation:
            return False

        # Verify worker matches
        worker = self._session.execute(
            select(Worker).where(Worker.id == allocation.worker_id)
        ).scalar_one()

        if worker.node_id != worker_id:
            logger.warning(f"Allocation claim mismatch: expected {worker.node_id}, got {worker_id}")
            return False

        allocation.status = AllocationStatus.CLAIMED
        allocation.claimed_at = datetime.now(timezone.utc)
        self._session.flush()

        logger.info(f"Allocation {allocation_id} claimed by {worker_id}")
        return True

    def activate_allocation(self, allocation_id: str) -> bool:
        """Activate an allocation (worker started working).

        Args:
            allocation_id: Allocation ID.

        Returns:
            True if activated.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> active = service.activate_allocation("alloc-1")
        """
        alloc_uuid = uuid.UUID(allocation_id)

        stmt = select(Allocation).where(
            Allocation.id == alloc_uuid,
            Allocation.status == AllocationStatus.CLAIMED,
        )
        allocation = self._session.execute(stmt).scalar_one_or_none()

        if not allocation:
            return False

        allocation.status = AllocationStatus.ACTIVE
        self._session.flush()
        return True

    def release_allocation(self, allocation_id: str) -> bool:
        """Release an allocation.

        Args:
            allocation_id: Allocation ID.

        Returns:
            True if released.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> released = service.release_allocation("alloc-1")
        """
        alloc_uuid = uuid.UUID(allocation_id)

        stmt = select(Allocation).where(Allocation.id == alloc_uuid)
        allocation = self._session.execute(stmt).scalar_one_or_none()

        if not allocation:
            return False

        allocation.status = AllocationStatus.RELEASED
        allocation.released_at = datetime.now(timezone.utc)

        # Mark worker as idle
        worker = self._session.execute(
            select(Worker).where(Worker.id == allocation.worker_id)
        ).scalar_one()
        worker.status = "idle"

        self._session.flush()

        # Release Redis lease
        if self._redis:
            run = self._session.execute(select(Run).where(Run.id == allocation.run_id)).scalar_one()
            self._redis.release_lease(str(run.id), worker.node_id)

        logger.info(f"Released allocation {allocation_id}")
        return True

    def extend_lease(self, allocation_id: str, duration_seconds: int) -> bool:
        """Extend an allocation lease.

        Args:
            allocation_id: Allocation ID.
            duration_seconds: Additional duration.

        Returns:
            True if extended.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> extended = service.extend_lease("alloc-1", duration_seconds=600)
        """
        alloc_uuid = uuid.UUID(allocation_id)

        stmt = select(Allocation).where(
            Allocation.id == alloc_uuid,
            Allocation.status.in_([AllocationStatus.CLAIMED, AllocationStatus.ACTIVE]),
        )
        allocation = self._session.execute(stmt).scalar_one_or_none()

        if not allocation:
            return False

        allocation.lease_expires_at = allocation.lease_expires_at + timedelta(
            seconds=duration_seconds
        )
        self._session.flush()

        # Extend Redis lease
        if self._redis:
            worker = self._session.execute(
                select(Worker).where(Worker.id == allocation.worker_id)
            ).scalar_one()
            self._redis.extend_lease(str(allocation.run_id), worker.node_id, duration_seconds)

        return True

    def get_run_allocations(self, run_id: str) -> list[AllocationInfo]:
        """Get all allocations for a run.

        Args:
            run_id: Run ID.

        Returns:
            List of allocations.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> allocations = service.get_run_allocations("run-1")
        """
        run_uuid = uuid.UUID(run_id)

        stmt = select(Allocation).where(Allocation.run_id == run_uuid)
        allocations = self._session.execute(stmt).scalars().all()

        result = []
        for allocation in allocations:
            worker = self._session.execute(
                select(Worker).where(Worker.id == allocation.worker_id)
            ).scalar_one()
            result.append(self._to_allocation_info(allocation, worker))

        return result

    def release_run_allocations(self, run_id: str) -> int:
        """Release all allocations for a run.

        Args:
            run_id: Run ID.

        Returns:
            Number of released allocations.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> released = service.release_run_allocations("run-1")
        """
        run_uuid = uuid.UUID(run_id)

        stmt = select(Allocation).where(
            Allocation.run_id == run_uuid,
            Allocation.status.in_(
                [
                    AllocationStatus.PENDING,
                    AllocationStatus.CLAIMED,
                    AllocationStatus.ACTIVE,
                ]
            ),
        )
        allocations = self._session.execute(stmt).scalars().all()

        count = 0
        for allocation in allocations:
            allocation.status = AllocationStatus.RELEASED
            allocation.released_at = datetime.now(timezone.utc)

            # Mark worker as idle
            worker = self._session.execute(
                select(Worker).where(Worker.id == allocation.worker_id)
            ).scalar_one()
            worker.status = "idle"

            if self._redis:
                self._redis.release_lease(run_id, worker.node_id)

            count += 1

        self._session.flush()
        logger.info(f"Released {count} allocations for run {run_id}")
        return count

    def expire_stale_allocations(self) -> int:
        """Expire allocations past their lease time.

        Returns:
            Number of expired allocations.

        Example:
            >>> from sqlalchemy import create_engine
            >>> from sqlalchemy.orm import sessionmaker
            >>> from distensor.cloud.services.allocation import AllocationService
            >>> engine = create_engine("postgresql://user:pass@localhost:5432/distensor")
            >>> Session = sessionmaker(bind=engine)
            >>> service = AllocationService(Session())
            >>> expired = service.expire_stale_allocations()
        """
        now = datetime.now(timezone.utc)

        stmt = select(Allocation).where(
            Allocation.status.in_(
                [
                    AllocationStatus.PENDING,
                    AllocationStatus.CLAIMED,
                    AllocationStatus.ACTIVE,
                ]
            ),
            Allocation.lease_expires_at < now,
        )
        allocations = self._session.execute(stmt).scalars().all()

        count = 0
        for allocation in allocations:
            allocation.status = AllocationStatus.EXPIRED

            # Mark worker as idle
            worker = self._session.execute(
                select(Worker).where(Worker.id == allocation.worker_id)
            ).scalar_one()
            worker.status = "idle"
            count += 1

        if count:
            self._session.flush()
            logger.info(f"Expired {count} stale allocations")

        return count

    def _to_allocation_info(self, allocation: Allocation, worker: Worker) -> AllocationInfo:
        """Convert to AllocationInfo.

        Args:
            allocation: Allocation model.
            worker: Worker model.

        Returns:
            AllocationInfo.
        """
        # ``Allocation.status`` is declared as ``Mapped[int]`` backed by an
        # ``Integer`` column, so SQLAlchemy hands us a plain ``int`` on
        # read (even though writes accept the ``AllocationStatus`` IntEnum).
        # Normalize to the enum so ``.name`` always works.
        status = allocation.status
        if not isinstance(status, AllocationStatus):
            status = AllocationStatus(int(status))
        return AllocationInfo(
            id=str(allocation.id),
            run_id=str(allocation.run_id),
            worker_id=str(allocation.worker_id),
            node_id=worker.node_id,
            endpoint=worker.endpoint,
            p2p_endpoint=worker.p2p_endpoint,
            status=status.name,
            lease_expires_at=allocation.lease_expires_at.timestamp(),
            role=allocation.role,
            dp_rank=allocation.dp_rank,
            tp_rank=allocation.tp_rank,
            pp_rank=allocation.pp_rank,
        )
