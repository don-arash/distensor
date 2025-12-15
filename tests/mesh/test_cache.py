"""Tests for mesh.cache module."""

import time

from absl.testing import absltest

from distensor.mesh.cache import TTLCache, get_mesh_cache


class TTLCacheTest(absltest.TestCase):
    def test_set_and_get(self) -> None:
        cache: TTLCache[str] = TTLCache(default_ttl=60.0)
        cache.set("key1", "value1")
        self.assertEqual(cache.get("key1"), "value1")

    def test_get_missing_key(self) -> None:
        cache: TTLCache[str] = TTLCache()
        self.assertIsNone(cache.get("nonexistent"))

    def test_ttl_expiration(self) -> None:
        cache: TTLCache[str] = TTLCache(default_ttl=0.1)  # 100ms
        cache.set("key1", "value1")
        self.assertEqual(cache.get("key1"), "value1")
        time.sleep(0.15)  # Wait for expiration
        self.assertIsNone(cache.get("key1"))

    def test_custom_ttl(self) -> None:
        cache: TTLCache[str] = TTLCache(default_ttl=60.0)
        cache.set("key1", "value1", ttl=0.1)
        self.assertEqual(cache.get("key1"), "value1")
        time.sleep(0.15)
        self.assertIsNone(cache.get("key1"))

    def test_invalidate(self) -> None:
        cache: TTLCache[str] = TTLCache()
        cache.set("key1", "value1")
        self.assertTrue(cache.invalidate("key1"))
        self.assertIsNone(cache.get("key1"))

    def test_invalidate_missing(self) -> None:
        cache: TTLCache[str] = TTLCache()
        self.assertFalse(cache.invalidate("nonexistent"))

    def test_invalidate_all(self) -> None:
        cache: TTLCache[str] = TTLCache()
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        count = cache.invalidate_all()
        self.assertEqual(count, 2)
        self.assertIsNone(cache.get("key1"))
        self.assertIsNone(cache.get("key2"))

    def test_cleanup_expired(self) -> None:
        cache: TTLCache[str] = TTLCache(default_ttl=0.1)
        cache.set("key1", "value1")
        cache.set("key2", "value2", ttl=60.0)  # Long TTL
        time.sleep(0.15)
        count = cache.cleanup_expired()
        self.assertEqual(count, 1)  # Only key1 expired
        self.assertIsNone(cache.get("key1"))
        self.assertEqual(cache.get("key2"), "value2")

    def test_len(self) -> None:
        cache: TTLCache[str] = TTLCache()
        self.assertEqual(len(cache), 0)
        cache.set("key1", "value1")
        self.assertEqual(len(cache), 1)
        cache.set("key2", "value2")
        self.assertEqual(len(cache), 2)

    def test_overwrite(self) -> None:
        cache: TTLCache[str] = TTLCache()
        cache.set("key1", "value1")
        cache.set("key1", "value2")
        self.assertEqual(cache.get("key1"), "value2")


class GetMeshCacheTest(absltest.TestCase):
    def test_returns_cache(self) -> None:
        cache = get_mesh_cache()
        self.assertIsInstance(cache, TTLCache)

    def test_returns_same_instance(self) -> None:
        cache1 = get_mesh_cache()
        cache2 = get_mesh_cache()
        self.assertIs(cache1, cache2)


if __name__ == "__main__":
    absltest.main()
