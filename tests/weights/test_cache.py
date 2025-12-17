"""Tests for local cache and models API."""

import tempfile
import time
from pathlib import Path

from absl.testing import absltest

from distensor.weights.cache import (
    CacheEntry,
    LocalCache,
    ModelInfo,
    ModelsAPI,
)


class CacheEntryTest(absltest.TestCase):
    """Tests for CacheEntry class."""

    def test_create_entry(self) -> None:
        """Test creating cache entry."""
        entry = CacheEntry(
            model_id="test-model",
            pp_rank=0,
            tp_rank=1,
            path=Path("/tmp/test.safetensors"),
            size_bytes=1000,
            created_at=time.time(),
            last_accessed=time.time(),
            checksum="sha256:abc",
        )
        self.assertEqual(entry.model_id, "test-model")
        self.assertEqual(entry.pp_rank, 0)
        self.assertEqual(entry.tp_rank, 1)

    def test_to_dict_from_dict(self) -> None:
        """Test round-trip serialization."""
        now = time.time()
        entry = CacheEntry(
            model_id="model",
            pp_rank=1,
            tp_rank=2,
            path=Path("/cache/shard.bin"),
            size_bytes=500,
            created_at=now,
            last_accessed=now,
            checksum="sha256:xyz",
        )

        d = entry.to_dict()
        restored = CacheEntry.from_dict(d)

        self.assertEqual(restored.model_id, "model")
        self.assertEqual(restored.pp_rank, 1)
        self.assertEqual(restored.tp_rank, 2)
        self.assertEqual(restored.path, Path("/cache/shard.bin"))


class LocalCacheTest(absltest.TestCase):
    """Tests for LocalCache class."""

    def setUp(self) -> None:
        """Create temp directory for cache."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name)
        # Very small cache for testing eviction (1000 bytes)
        self.cache = LocalCache(cache_dir=self.cache_dir, max_size_gb=0.000001)

    def tearDown(self) -> None:
        """Clean up temp directory."""
        self.temp_dir.cleanup()

    def test_store_and_get_shard(self) -> None:
        """Test storing and retrieving a shard."""
        data = b"test shard data"
        path = self.cache.store_shard("model1", pp_rank=0, tp_rank=0, data=data)

        self.assertTrue(path.exists())
        self.assertEqual(path.read_bytes(), data)

        retrieved = self.cache.get_shard("model1", 0, 0)
        self.assertEqual(retrieved, path)

    def test_get_nonexistent_shard(self) -> None:
        """Test getting shard that doesn't exist."""
        result = self.cache.get_shard("nonexistent", 0, 0)
        self.assertIsNone(result)

    def test_store_from_file(self) -> None:
        """Test storing shard from file."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"source file data")
            source_path = Path(f.name)

        try:
            path = self.cache.store_shard_from_file(
                "model2", 1, 1, source_path, checksum="sha256:test"
            )
            self.assertTrue(path.exists())
            self.assertEqual(path.read_bytes(), b"source file data")
        finally:
            source_path.unlink()

    def test_current_size(self) -> None:
        """Test current size tracking."""
        self.assertEqual(self.cache.current_size_bytes, 0)

        self.cache.store_shard("m1", 0, 0, b"x" * 100)
        self.assertEqual(self.cache.current_size_bytes, 100)

        self.cache.store_shard("m1", 0, 1, b"y" * 200)
        self.assertEqual(self.cache.current_size_bytes, 300)

    def test_lru_eviction(self) -> None:
        """Test LRU eviction when cache is full."""
        # Store shards that exceed cache limit
        self.cache.store_shard("m1", 0, 0, b"a" * 400)
        time.sleep(0.01)  # Ensure different access times
        self.cache.store_shard("m2", 0, 0, b"b" * 400)
        time.sleep(0.01)
        self.cache.store_shard("m3", 0, 0, b"c" * 400)

        # m1 should have been evicted (oldest)
        self.assertIsNone(self.cache.get_shard("m1", 0, 0))

    def test_access_updates_lru(self) -> None:
        """Test that access updates LRU timestamp."""
        # Use 500 byte items so 2 fit in cache (1000) but 3 don't
        self.cache.store_shard("m1", 0, 0, b"a" * 500)
        time.sleep(0.01)
        self.cache.store_shard("m2", 0, 0, b"b" * 500)

        # Access m1 to update its timestamp
        self.cache.get_shard("m1", 0, 0)
        time.sleep(0.01)

        # Now store m3 - should evict m2 not m1 (m2 was least recently accessed)
        self.cache.store_shard("m3", 0, 0, b"c" * 500)

        self.assertIsNotNone(self.cache.get_shard("m1", 0, 0))
        self.assertIsNone(self.cache.get_shard("m2", 0, 0))

    def test_delete_model(self) -> None:
        """Test deleting all shards for a model."""
        self.cache.store_shard("model", 0, 0, b"a" * 100)
        self.cache.store_shard("model", 0, 1, b"b" * 100)
        self.cache.store_shard("other", 0, 0, b"c" * 100)

        freed = self.cache.delete_model("model")
        self.assertEqual(freed, 200)

        self.assertIsNone(self.cache.get_shard("model", 0, 0))
        self.assertIsNone(self.cache.get_shard("model", 0, 1))
        self.assertIsNotNone(self.cache.get_shard("other", 0, 0))

    def test_list_models(self) -> None:
        """Test listing cached models."""
        self.cache.store_shard("model_a", 0, 0, b"a")
        self.cache.store_shard("model_b", 0, 0, b"b")
        self.cache.store_shard("model_a", 0, 1, b"c")

        models = self.cache.list_models()
        self.assertIn("model_a", models)
        self.assertIn("model_b", models)
        self.assertEqual(len(models), 2)

    def test_get_model_size(self) -> None:
        """Test getting total size for a model."""
        self.cache.store_shard("model", 0, 0, b"a" * 100)
        self.cache.store_shard("model", 0, 1, b"b" * 50)

        size = self.cache.get_model_size("model")
        self.assertEqual(size, 150)

    def test_clear(self) -> None:
        """Test clearing entire cache."""
        self.cache.store_shard("m1", 0, 0, b"a" * 100)
        self.cache.store_shard("m2", 0, 0, b"b" * 200)

        freed = self.cache.clear()
        self.assertEqual(freed, 300)
        self.assertEqual(self.cache.current_size_bytes, 0)
        self.assertEqual(self.cache.list_models(), [])

    def test_persistence(self) -> None:
        """Test cache index persists across instances."""
        self.cache.store_shard("persistent", 0, 0, b"data")

        # Create new cache instance with same directory
        cache2 = LocalCache(cache_dir=self.cache_dir)

        retrieved = cache2.get_shard("persistent", 0, 0)
        self.assertIsNotNone(retrieved)

    def test_handles_deleted_files(self) -> None:
        """Test cache handles externally deleted files."""
        path = self.cache.store_shard("model", 0, 0, b"data")

        # Delete file externally
        path.unlink()

        # Should return None, not error
        result = self.cache.get_shard("model", 0, 0)
        self.assertIsNone(result)


class ModelInfoTest(absltest.TestCase):
    """Tests for ModelInfo class."""

    def test_create_info(self) -> None:
        """Test creating model info."""
        info = ModelInfo(
            model_id="test",
            source="local",
            shards=4,
            total_size_bytes=1000000,
            configurations=[(2, 2), (4, 1)],
            created_at=time.time(),
        )
        self.assertEqual(info.model_id, "test")
        self.assertEqual(info.shards, 4)

    def test_to_dict(self) -> None:
        """Test serialization."""
        info = ModelInfo(
            model_id="test",
            source="local",
            shards=2,
            total_size_bytes=500,
        )
        d = info.to_dict()
        self.assertEqual(d["model_id"], "test")
        self.assertEqual(d["shards"], 2)


class ModelsAPITest(absltest.TestCase):
    """Tests for ModelsAPI class."""

    def setUp(self) -> None:
        """Create temp cache for API."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name)
        self.cache = LocalCache(cache_dir=self.cache_dir)
        self.api = ModelsAPI(cache=self.cache)

    def tearDown(self) -> None:
        """Clean up."""
        self.temp_dir.cleanup()

    def test_list_empty(self) -> None:
        """Test listing empty cache."""
        models = self.api.list()
        self.assertEqual(models, [])

    def test_list_with_models(self) -> None:
        """Test listing cached models."""
        self.cache.store_shard("model_a", 0, 0, b"a")
        self.cache.store_shard("model_b", 0, 0, b"b")

        models = self.api.list()
        model_ids = [m.model_id for m in models]
        self.assertIn("model_a", model_ids)
        self.assertIn("model_b", model_ids)

    def test_delete(self) -> None:
        """Test deleting a model."""
        self.cache.store_shard("to_delete", 0, 0, b"data")

        result = self.api.delete("to_delete")
        self.assertTrue(result)

        result = self.api.delete("nonexistent")
        self.assertFalse(result)

    def test_get_info(self) -> None:
        """Test getting model info."""
        self.cache.store_shard("model", 0, 0, b"a" * 100)
        self.cache.store_shard("model", 0, 1, b"b" * 100)

        info = self.api.get_info("model")
        self.assertIsNotNone(info)
        self.assertEqual(info.model_id, "model")
        self.assertEqual(info.shards, 2)
        self.assertEqual(info.total_size_bytes, 200)

    def test_get_info_not_found(self) -> None:
        """Test getting info for missing model."""
        info = self.api.get_info("missing")
        self.assertIsNone(info)

    def test_get_manifest(self) -> None:
        """Test getting manifest for cached model."""
        self.cache.store_shard("model", 0, 0, b"a")
        self.cache.store_shard("model", 0, 1, b"b")
        self.cache.store_shard("model", 1, 0, b"c")
        self.cache.store_shard("model", 1, 1, b"d")

        manifest = self.api.get_manifest("model")
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.model_id, "model")
        self.assertEqual(len(manifest.shards), 4)
        self.assertEqual(manifest.config.tp_degree, 2)
        self.assertEqual(manifest.config.pp_degree, 2)

    def test_get_manifest_not_found(self) -> None:
        """Test getting manifest for missing model."""
        manifest = self.api.get_manifest("missing")
        self.assertIsNone(manifest)

    def test_configure_remote(self) -> None:
        """Test configuring remote URL (stub)."""
        # Just verify it doesn't error
        self.api.configure_remote("https://cache.example.com", _api_key="key")


if __name__ == "__main__":
    absltest.main()

