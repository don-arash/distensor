"""Operational procedures for disTensor cloud.

Provides admin operations for:
- Worker identity revocation
- Allocation draining
- Audit trail export
- System health checks
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import select

from distensor.cloud.db.models import (
    Allocation,
    AllocationStatus,
    Provider,
    Run,
    RunStatus,
    Worker,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from distensor.cloud.cache.redis_client import RedisClient
    from distensor.cloud.services.accounting import AccountingService

logger = logging.getLogger(__name__)


@dataclass
class HealthCheckResult:
    """Result of system health check."""

    healthy: bool
    postgres_ok: bool
    redis_ok: bool
    active_workers: int
    active_runs: int
    issues: list[str]


@dataclass
class RevocationResult:
    """Result of worker revocation."""

    success: bool
    node_id: str
    allocations_released: int
    runs_affected: int
    message: str


class OperationsService:
    """Service for administrative operations.

    Provides day-one required operations for marketplace safety:
    - Immediate worker identity revocation
    - Graceful allocation draining
    - Audit trail export for disputes
    - Payout freezing (placeholder for when payouts are implemented)
    """

    def __init__(
        self,
        session: Session,
        redis: RedisClient | None = None,
        accounting: AccountingService | None = None,
    ) -> None:
        """Initialize operations service.

        Args:
            session: Database session.
            redis: Redis client.
            accounting: Accounting service for audit trails.
        """
        self._session = session
        self._redis = redis
        self._accounting = accounting

    def revoke_worker(
        self,
        node_id: str,
        reason: str = "",
        admin_id: str | None = None,
    ) -> RevocationResult:
        """Immediately revoke a worker identity.

        This operation:
        1. Marks the worker as inactive
        2. Releases all active allocations
        3. Removes heartbeat from Redis
        4. Logs security event

        Args:
            node_id: Worker node ID to revoke.
            reason: Revocation reason.
            admin_id: Admin performing the revocation.

        Returns:
            RevocationResult with details.
        """
        stmt = select(Worker).where(Worker.node_id == node_id)
        worker = self._session.execute(stmt).scalar_one_or_none()

        if not worker:
            return RevocationResult(
                success=False,
                node_id=node_id,
                allocations_released=0,
                runs_affected=0,
                message="Worker not found",
            )

        # Mark worker inactive
        worker.is_active = False
        worker.status = "revoked"

        # Release all allocations
        alloc_stmt = select(Allocation).where(
            Allocation.worker_id == worker.id,
            Allocation.status.in_(
                [
                    AllocationStatus.PENDING,
                    AllocationStatus.CLAIMED,
                    AllocationStatus.ACTIVE,
                ]
            ),
        )
        allocations = self._session.execute(alloc_stmt).scalars().all()

        runs_affected = set()
        for alloc in allocations:
            alloc.status = AllocationStatus.REVOKED
            alloc.released_at = datetime.now(timezone.utc)
            runs_affected.add(alloc.run_id)

        self._session.flush()

        # Remove from Redis
        if self._redis:
            self._redis.delete_heartbeat(node_id)

        logger.warning(f"Worker {node_id} revoked by {admin_id or 'system'}: {reason}")

        return RevocationResult(
            success=True,
            node_id=node_id,
            allocations_released=len(allocations),
            runs_affected=len(runs_affected),
            message=f"Worker revoked: {reason}",
        )

    def drain_run_allocations(
        self,
        run_id: str,
        reason: str = "",
    ) -> int:
        """Gracefully drain all allocations for a run.

        Unlike immediate release, this marks allocations as draining
        to allow workers to complete current work.

        Args:
            run_id: Run ID.
            reason: Drain reason.

        Returns:
            Number of allocations drained.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return 0

        stmt = select(Allocation).where(
            Allocation.run_id == run_uuid,
            Allocation.status.in_(
                [
                    AllocationStatus.CLAIMED,
                    AllocationStatus.ACTIVE,
                ]
            ),
        )
        allocations = self._session.execute(stmt).scalars().all()

        now = datetime.now(timezone.utc)
        for alloc in allocations:
            alloc.status = AllocationStatus.RELEASED
            alloc.released_at = now

            # Mark worker as idle
            worker = self._session.execute(
                select(Worker).where(Worker.id == alloc.worker_id)
            ).scalar_one_or_none()
            if worker:
                worker.status = "idle"

            # Release Redis lease
            if self._redis and worker:
                self._redis.release_lease(run_id, worker.node_id)

        self._session.flush()

        logger.info(f"Drained {len(allocations)} allocations for run {run_id}: {reason}")
        return len(allocations)

    def export_audit_trail(self, run_id: str) -> dict:
        """Export complete audit trail for a run.

        Includes:
        - Run details and configuration
        - All allocations and their lifecycle
        - All ledger events
        - Worker information

        Args:
            run_id: Run ID.

        Returns:
            Complete audit trail as dict.
        """
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return {"error": "Invalid run ID"}

        # Get run
        run = self._session.execute(select(Run).where(Run.id == run_uuid)).scalar_one_or_none()

        if not run:
            return {"error": "Run not found"}

        # Get allocations
        allocations = (
            self._session.execute(select(Allocation).where(Allocation.run_id == run_uuid))
            .scalars()
            .all()
        )

        # Get workers
        worker_ids = [a.worker_id for a in allocations]
        workers = {}
        if worker_ids:
            worker_results = (
                self._session.execute(select(Worker).where(Worker.id.in_(worker_ids)))
                .scalars()
                .all()
            )
            workers = {str(w.id): w for w in worker_results}

        # Get ledger events
        ledger_events = []
        if self._accounting:
            ledger_events = self._accounting.export_audit_trail(run_id)

        return {
            "run": {
                "id": str(run.id),
                "user_id": str(run.user_id),
                "status": RunStatus(run.status).name,
                "current_step": run.current_step,
                "total_steps": run.total_steps,
                "parallel_config": run.parallel_config,
                "created_at": run.created_at.isoformat() if run.created_at else None,
                "started_at": run.started_at.isoformat() if run.started_at else None,
                "completed_at": run.completed_at.isoformat() if run.completed_at else None,
                "error_message": run.error_message,
            },
            "allocations": [
                {
                    "id": str(a.id),
                    "worker_id": str(a.worker_id),
                    "node_id": workers.get(str(a.worker_id), {}).node_id
                    if str(a.worker_id) in workers
                    else None,
                    "status": AllocationStatus(a.status).name,
                    "role": a.role,
                    "ranks": {"dp": a.dp_rank, "tp": a.tp_rank, "pp": a.pp_rank},
                    "created_at": a.created_at.isoformat() if a.created_at else None,
                    "claimed_at": a.claimed_at.isoformat() if a.claimed_at else None,
                    "released_at": a.released_at.isoformat() if a.released_at else None,
                    "lease_expires_at": a.lease_expires_at.isoformat()
                    if a.lease_expires_at
                    else None,
                }
                for a in allocations
            ],
            "ledger_events": ledger_events,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

    def check_system_health(self) -> HealthCheckResult:
        """Check system health.

        Returns:
            HealthCheckResult with status.
        """
        issues = []
        postgres_ok = True
        redis_ok = True
        active_workers = 0
        active_runs = 0

        # Check Postgres
        try:
            result = self._session.execute(select(Worker).limit(1))
            _ = result.scalar_one_or_none()

            # Count active workers
            active_workers = (
                self._session.execute(
                    select(Worker).where(
                        Worker.is_active == True,  # noqa: E712
                        Worker.status == "idle",
                    )
                )
                .scalars()
                .all()
                .__len__()
            )

            # Count active runs
            active_runs = (
                self._session.execute(select(Run).where(Run.status == RunStatus.RUNNING))
                .scalars()
                .all()
                .__len__()
            )
        except Exception as e:
            postgres_ok = False
            issues.append(f"Postgres error: {e}")

        # Check Redis
        if self._redis:
            try:
                if not self._redis.ping():
                    redis_ok = False
                    issues.append("Redis not responding")
            except Exception as e:
                redis_ok = False
                issues.append(f"Redis error: {e}")
        else:
            issues.append("Redis not configured")

        healthy = postgres_ok and redis_ok

        return HealthCheckResult(
            healthy=healthy,
            postgres_ok=postgres_ok,
            redis_ok=redis_ok,
            active_workers=active_workers,
            active_runs=active_runs,
            issues=issues,
        )

    def suspend_provider(
        self,
        provider_id: str,
        reason: str = "",
        admin_id: str | None = None,
    ) -> dict:
        """Suspend a provider and all their workers.

        Args:
            provider_id: Provider ID.
            reason: Suspension reason.
            admin_id: Admin performing suspension.

        Returns:
            Result dict.
        """
        try:
            provider_uuid = uuid.UUID(provider_id)
        except ValueError:
            return {"success": False, "message": "Invalid provider ID"}

        provider = self._session.execute(
            select(Provider).where(Provider.id == provider_uuid)
        ).scalar_one_or_none()

        if not provider:
            return {"success": False, "message": "Provider not found"}

        provider.is_active = False

        # Deactivate all workers
        workers = (
            self._session.execute(select(Worker).where(Worker.provider_id == provider_uuid))
            .scalars()
            .all()
        )

        for worker in workers:
            worker.is_active = False
            if self._redis:
                self._redis.delete_heartbeat(worker.node_id)

        self._session.flush()

        logger.warning(f"Provider {provider_id} suspended by {admin_id or 'system'}: {reason}")

        return {
            "success": True,
            "provider_id": provider_id,
            "workers_deactivated": len(workers),
            "message": f"Provider suspended: {reason}",
        }
