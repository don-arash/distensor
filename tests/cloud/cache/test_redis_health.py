"""Tests for worker health snapshot storage in RedisClient.

Uses a hand-rolled FakeRedis that implements the subset of operations
``store_worker_health`` and ``get_worker_health`` exercise (``set``,
``get``). No external Redis or ``fakeredis`` dependency required.
"""

from __future__ import annotations

from absl.testing import absltest

from distensor.cloud.cache.redis_client import RedisClient


class _FakeRedisClient:
    """Minimal in-memory Redis stand-in for health snapshot tests."""

    def __init__(self) -> None:
        self._kv: dict[str, str] = {}

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        del ex  # TTL not emulated in tests
        self._kv[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self._kv.get(key)


def _make_client() -> RedisClient:
    """Return a RedisClient wired to an in-memory fake (no real Redis)."""
    # Bypass __init__ to avoid touching a real Redis URL.
    client: RedisClient = object.__new__(RedisClient)
    client._client = _FakeRedisClient()  # type: ignore[attr-defined]
    return client


class WorkerHealthStorageTest(absltest.TestCase):
    def test_store_and_get_health(self) -> None:
        client = _make_client()
        checks = [
            {"name": "gpu_available", "ok": True, "detail": ""},
            {"name": "disk_space", "ok": False, "detail": "low"},
        ]
        captured_at = 1_700_000_000.5

        client.store_worker_health("node-1", checks=checks, captured_at=captured_at)
        result = client.get_worker_health("node-1")

        self.assertIsNotNone(result)
        self.assertIn("checks", result)
        self.assertIn("captured_at", result)
        self.assertIsInstance(result["checks"], list)
        self.assertLen(result["checks"], 2)
        self.assertEqual(result["checks"][0]["name"], "gpu_available")
        self.assertTrue(result["checks"][0]["ok"])
        self.assertEqual(result["checks"][1]["name"], "disk_space")
        self.assertFalse(result["checks"][1]["ok"])
        self.assertAlmostEqual(result["captured_at"], captured_at)

    def test_get_health_missing_returns_none(self) -> None:
        client = _make_client()
        result = client.get_worker_health("nonexistent-node")
        self.assertIsNone(result)


if __name__ == "__main__":
    absltest.main()
