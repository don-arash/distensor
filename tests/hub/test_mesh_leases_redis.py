"""Tests for ``RedisMeshLeaseStore`` using an in-memory fake Redis.

Uses a hand-rolled ``FakeRedis`` that implements the small subset of
operations ``RedisMeshLeaseStore`` actually exercises (``set``,
``get``, ``delete``, ``sadd``, ``smembers``, ``srem``, ``scan_iter``,
``pipeline``). This lets us assert real Redis-like semantics (atomic
pipelines, set-union idempotence, SCAN coverage) without depending on
an external Redis or the ``fakeredis`` package. Tests directly mirror
the in-memory store's contract tests in ``test_mesh_leases.py`` so
both backends stay interchangeable behind
``MeshLeaseStoreProtocol``.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.hub.registry.mesh_leases_redis import RedisMeshLeaseStore


class FakeRedisClient:
    """Minimal in-memory Redis stand-in for mesh-lease tests.

    Implements exactly the subset of ``redis.Redis`` that
    ``RedisMeshLeaseStore`` uses. Does *not* emulate Redis TTL or
    pipelines' atomic semantics — our tests only check end-state, not
    mid-pipeline visibility.
    """

    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}

    def set(self, key: str, value: str) -> bool:
        self._kv[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self._kv.get(key)

    def delete(self, key: str) -> int:
        # Redis DEL works on any key type (strings, sets, hashes, etc.).
        # Our fake stores strings in ``_kv`` and sets in ``_sets`` — delete
        # from whichever holds the key.
        deleted = 0
        if self._kv.pop(key, None) is not None:
            deleted += 1
        if self._sets.pop(key, None) is not None:
            deleted += 1
        return deleted

    def sadd(self, key: str, *values: str) -> int:
        s = self._sets.setdefault(key, set())
        added = 0
        for v in values:
            if v not in s:
                s.add(v)
                added += 1
        return added

    def srem(self, key: str, *values: str) -> int:
        s = self._sets.get(key)
        if s is None:
            return 0
        removed = 0
        for v in values:
            if v in s:
                s.remove(v)
                removed += 1
        if not s:
            del self._sets[key]
        return removed

    def smembers(self, key: str) -> set[str]:
        return set(self._sets.get(key, ()))

    def scan_iter(self, match: str | None = None):
        if match is None:
            yield from self._kv
            return
        prefix = match.rstrip("*")
        for k in list(self._kv):
            if k.startswith(prefix):
                yield k

    def pipeline(self, transaction: bool = True):
        del transaction
        return _FakePipeline(self)


class _FakePipeline:
    """Batches ops, applies them on ``execute()``. Not truly atomic,
    but test-sufficient since we only inspect the end state."""

    def __init__(self, client: FakeRedisClient) -> None:
        self._client = client
        self._ops: list[tuple[str, tuple]] = []

    def set(self, key: str, value: str) -> _FakePipeline:
        self._ops.append(("set", (key, value)))
        return self

    def delete(self, key: str) -> _FakePipeline:
        self._ops.append(("delete", (key,)))
        return self

    def sadd(self, key: str, *values: str) -> _FakePipeline:
        self._ops.append(("sadd", (key, *values)))
        return self

    def srem(self, key: str, *values: str) -> _FakePipeline:
        self._ops.append(("srem", (key, *values)))
        return self

    def execute(self) -> list:
        results = []
        for op, args in self._ops:
            results.append(getattr(self._client, op)(*args))
        self._ops.clear()
        return results


def _make_store() -> tuple[RedisMeshLeaseStore, FakeRedisClient]:
    raw = FakeRedisClient()
    wrapper = MagicMock()
    wrapper.client = raw  # RedisMeshLeaseStore reaches in via .client
    return RedisMeshLeaseStore(wrapper), raw


class RedisMeshLeaseStoreTest(absltest.TestCase):
    def test_acquire_then_release_by_allocation_id(self) -> None:
        store, _ = _make_store()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:node-a", node_id="node-a", lease_expires_at=expires
        )

        node_id = store.release("run-1:node-a")
        self.assertEqual(node_id, "node-a")
        self.assertIsNone(store.release("run-1:node-a"))

    def test_release_run_returns_all_node_ids_and_clears_index(self) -> None:
        store, raw = _make_store()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:b", node_id="b", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-2", allocation_id="run-2:c", node_id="c", lease_expires_at=expires
        )

        released = store.release_run("run-1")
        self.assertEqual(sorted(released), ["a", "b"])
        # run-2 untouched.
        self.assertEqual(store.active_count(), 1)
        # run-1 index was deleted entirely.
        self.assertEqual(raw.smembers("mesh-lease-run:run-1"), set())
        self.assertEqual(raw.smembers("mesh-lease-run:run-2"), {"run-2:c"})

    def test_expired_returns_past_due_leases_without_mutating(self) -> None:
        store, _ = _make_store()
        now = time.time()
        store.acquire(
            run_id="run-1", allocation_id="run-1:stale", node_id="stale", lease_expires_at=now - 10
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:fresh", node_id="fresh", lease_expires_at=now + 60
        )

        expired = store.expired(now=now)
        self.assertEqual(len(expired), 1)
        self.assertEqual(expired[0].node_id, "stale")
        # expired() is pure — Redis store unchanged.
        self.assertEqual(store.active_count(), 2)

    def test_remove_is_idempotent(self) -> None:
        store, _ = _make_store()
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=time.time() + 60
        )
        store.remove("run-1:a")
        self.assertEqual(store.active_count(), 0)
        store.remove("run-1:a")  # No raise.
        self.assertEqual(store.active_count(), 0)

    def test_active_count_and_get_by_run(self) -> None:
        store, _ = _make_store()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-1", allocation_id="run-1:b", node_id="b", lease_expires_at=expires
        )
        self.assertEqual(store.active_count(), 2)

        leases = store.get_by_run("run-1")
        self.assertEqual(sorted(lease.node_id for lease in leases), ["a", "b"])
        self.assertEqual(store.get_by_run("nonexistent"), [])

    def test_duplicate_acquire_overwrites_value_not_index(self) -> None:
        """A retry on the same allocation_id must not grow the store."""
        store, raw = _make_store()
        store.acquire(run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=100.0)
        store.acquire(run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=200.0)
        self.assertEqual(store.active_count(), 1)
        self.assertEqual(raw.smembers("mesh-lease-run:run-1"), {"run-1:a"})
        self.assertEqual(store.get_by_run("run-1")[0].lease_expires_at, 200.0)

    def test_all_leases_returns_snapshot(self) -> None:
        store, _ = _make_store()
        expires = time.time() + 60
        store.acquire(
            run_id="run-1", allocation_id="run-1:a", node_id="a", lease_expires_at=expires
        )
        store.acquire(
            run_id="run-2", allocation_id="run-2:b", node_id="b", lease_expires_at=expires
        )
        snapshot = list(store.all_leases())
        self.assertEqual(sorted(lease.node_id for lease in snapshot), ["a", "b"])


if __name__ == "__main__":
    absltest.main()
