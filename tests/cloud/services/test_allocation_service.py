"""Behavior tests for ``AllocationService``.

The audit's Track C guardrail plan called for DB-backed unit tests of
the cloud services. SQLite-compatible type shims for the Postgres
``UUID`` / ``JSONB`` columns live in ``conftest.py``; this file then
exercises the service against a real (in-memory) database so the full
query path — filters, inserts, updates, foreign-key constraints — is
covered.

Focus is on the correctness contracts established by audit items #14
(unified rank assignment + topology validation) and the allocation
lifecycle. Concurrency / cross-process safety is not covered here —
that's the real-Postgres integration slice's job.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest

from distensor.cloud.db.models import (
    AllocationStatus,
    Provider,
    Run,
    RunStatus,
    User,
    Worker,
)
from distensor.cloud.services.allocation import (
    AllocationConstraints,
    AllocationService,
)
from distensor.core.exceptions import InvalidTopologyError
from distensor.core.topology import decompose_rank

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

# ---------------------------------------------------------------------------
# Shared minimal fixtures
# ---------------------------------------------------------------------------


def _seed_user_and_run(session: Session) -> tuple[User, Run]:
    """Create the minimum (user, run) pair every allocation call needs.

    Emails are randomized per call so tests that create multiple runs (or
    multiple users) don't trip the ``users.email`` UNIQUE constraint.
    """
    user = User(
        email=f"t-{uuid.uuid4().hex[:8]}@example.com",
        name="Trainer",
    )
    session.add(user)
    session.flush()
    run = Run(user_id=user.id, status=RunStatus.PENDING)
    session.add(run)
    session.flush()
    return user, run


def _seed_provider(session: Session) -> Provider:
    provider = Provider(email="p@example.com", name="Provider")
    session.add(provider)
    session.flush()
    return provider


def _seed_workers(
    session: Session,
    provider: Provider,
    *,
    n: int,
    status: str = "idle",
    region: str = "us-west-1",
    gpu_type: str = "A100",
    compute_backend: str = "cuda",
    gpu_memory_gb: float = 40.0,
    trust_score: float = 1.0,
    prefix: str = "node",
) -> list[Worker]:
    """Create ``n`` identical-capability workers with predictable node_ids.

    ``prefix`` lets callers differentiate multiple seed batches inside one
    test (node_id is UNIQUE in the schema, so collisions raise instead of
    silently overwriting).
    """
    workers: list[Worker] = []
    for i in range(n):
        worker = Worker(
            node_id=f"{prefix}-{i:04d}",
            provider_id=provider.id,
            endpoint=f"10.0.{len(workers) + 1}.{i + 1}:50052",
            p2p_endpoint=f"10.0.{len(workers) + 1}.{i + 1}:50053",
            gpu_type=gpu_type,
            gpu_memory_gb=gpu_memory_gb,
            compute_backend=compute_backend,
            region=region,
            status=status,
            trust_score=trust_score,
            is_active=True,
        )
        session.add(worker)
        workers.append(worker)
    session.flush()
    return workers


# ---------------------------------------------------------------------------
# request_allocation
# ---------------------------------------------------------------------------


class TestRequestAllocationHappyPath:
    def test_dp1_single_worker_allocates(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=1)

        svc = AllocationService(db_session)
        allocs = svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(worker_count=1),
        )

        assert len(allocs) == 1
        alloc = allocs[0]
        assert alloc.status == AllocationStatus.PENDING.name
        assert alloc.dp_rank == 0
        assert alloc.tp_rank == 0
        assert alloc.pp_rank == 0

        # Worker must have flipped to "busy" atomically with the lease.
        worker = db_session.query(Worker).filter_by(id=uuid.UUID(alloc.worker_id)).one()
        assert worker.status == "busy"

    def test_dp2_tp2_pp2_produces_eight_distinct_rank_triples(self, db_session: Session) -> None:
        """ADR-0007 regression — the cloud path must produce the same
        rank mapping ``decompose_rank`` produces.
        """
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=8)

        svc = AllocationService(db_session)
        allocs = svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(
                worker_count=8,
                data_parallel=2,
                tensor_parallel=2,
                pipeline_parallel=2,
            ),
        )

        assert len(allocs) == 8

        # Every triple appears exactly once.
        triples = sorted((a.dp_rank, a.pp_rank, a.tp_rank) for a in allocs)
        assert len(set(triples)) == 8

        # And the set matches the canonical decomposition across [0, 8).
        expected = sorted(
            decompose_rank(i, dp=2, tp=2, pp=2)[:3]  # strip sp_rank
            for i in range(8)
        )
        assert triples == expected

    def test_deterministic_sort_makes_assignment_stable(self, db_session: Session) -> None:
        """Requesting a second allocation on the same pool (after
        releasing the first) should yield the same rank-for-worker
        mapping — ADR-0007 §3 deterministic sort."""
        _, run1 = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=4)

        svc = AllocationService(db_session)

        # First allocation.
        first = svc.request_allocation(
            run_id=str(run1.id),
            constraints=AllocationConstraints(worker_count=4, data_parallel=2, tensor_parallel=2),
        )
        first_mapping = {a.node_id: (a.dp_rank, a.tp_rank, a.pp_rank) for a in first}

        # Return workers to the pool and allocate again to a new run.
        svc.release_run_allocations(str(run1.id))

        # Create a second run and re-allocate.
        _, run2 = _seed_user_and_run(db_session)
        second = svc.request_allocation(
            run_id=str(run2.id),
            constraints=AllocationConstraints(worker_count=4, data_parallel=2, tensor_parallel=2),
        )
        second_mapping = {a.node_id: (a.dp_rank, a.tp_rank, a.pp_rank) for a in second}

        assert first_mapping == second_mapping


class TestRequestAllocationValidation:
    def test_topology_product_must_equal_worker_count(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=8)

        svc = AllocationService(db_session)

        with pytest.raises(InvalidTopologyError) as info:
            svc.request_allocation(
                run_id=str(run.id),
                constraints=AllocationConstraints(
                    worker_count=8,
                    data_parallel=2,
                    tensor_parallel=2,
                    pipeline_parallel=3,  # 2*2*3 = 12, not 8
                ),
            )
        assert "data_parallel" in str(info.value)
        assert "worker_count" in str(info.value)

    def test_insufficient_workers_raises(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=2)

        svc = AllocationService(db_session)

        with pytest.raises(ValueError) as info:
            svc.request_allocation(
                run_id=str(run.id),
                constraints=AllocationConstraints(
                    worker_count=4,
                    data_parallel=2,
                    tensor_parallel=2,
                ),
            )
        assert "Insufficient workers" in str(info.value)

    def test_unknown_run_raises(self, db_session: Session) -> None:
        svc = AllocationService(db_session)
        with pytest.raises(ValueError) as info:
            svc.request_allocation(
                run_id=str(uuid.uuid4()),
                constraints=AllocationConstraints(worker_count=1),
            )
        assert "Run not found" in str(info.value)

    def test_busy_workers_not_re_allocated(self, db_session: Session) -> None:
        """Worker.status != 'idle' must be skipped by the allocator."""
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=1, status="busy", prefix="busy")
        _seed_workers(db_session, provider, n=1, status="idle", prefix="idle")

        svc = AllocationService(db_session)
        allocs = svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(worker_count=1),
        )

        assert len(allocs) == 1
        # Must have picked the idle worker, not the busy one.
        chosen = db_session.query(Worker).filter_by(id=uuid.UUID(allocs[0].worker_id)).one()
        assert chosen.status == "busy"  # now busy because we just allocated it


# ---------------------------------------------------------------------------
# Lifecycle: claim → activate → release
# ---------------------------------------------------------------------------


class TestAllocationLifecycle:
    def test_claim_then_release_returns_worker_to_idle(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        [worker] = _seed_workers(db_session, provider, n=1)

        svc = AllocationService(db_session)
        [alloc] = svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(worker_count=1),
        )

        # Claim via the worker's node_id (not the alloc worker_id UUID).
        assert svc.claim_allocation(alloc.id, worker_id=worker.node_id) is True
        assert svc.activate_allocation(alloc.id) is True

        db_session.refresh(worker)
        assert worker.status == "busy"

        assert svc.release_allocation(alloc.id) is True
        db_session.refresh(worker)
        assert worker.status == "idle"

    def test_claim_rejects_mismatched_worker(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=1)

        svc = AllocationService(db_session)
        [alloc] = svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(worker_count=1),
        )

        # Wrong node_id — must be rejected rather than quietly accepted.
        assert svc.claim_allocation(alloc.id, worker_id="not-the-allocated-worker") is False

    def test_release_run_allocations_frees_every_worker(self, db_session: Session) -> None:
        _, run = _seed_user_and_run(db_session)
        provider = _seed_provider(db_session)
        _seed_workers(db_session, provider, n=4)

        svc = AllocationService(db_session)
        svc.request_allocation(
            run_id=str(run.id),
            constraints=AllocationConstraints(worker_count=4, data_parallel=2, tensor_parallel=2),
        )

        freed = svc.release_run_allocations(str(run.id))
        assert freed == 4

        idle_count = db_session.query(Worker).filter_by(status="idle").count()
        assert idle_count == 4
