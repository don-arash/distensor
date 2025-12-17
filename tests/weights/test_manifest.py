"""Tests for shard manifest format."""

import tempfile
from pathlib import Path

from absl.testing import absltest

from distensor.weights.manifest import (
    ShardConfig,
    ShardInfo,
    ShardManifest,
    compute_file_checksum,
    create_manifest_for_config,
    create_shard_filename,
)


class ShardConfigTest(absltest.TestCase):
    """Tests for ShardConfig class."""

    def test_create_config(self) -> None:
        """Test creating shard config."""
        config = ShardConfig(tp_degree=4, pp_degree=2, dtype="bfloat16")
        self.assertEqual(config.tp_degree, 4)
        self.assertEqual(config.pp_degree, 2)
        self.assertEqual(config.dtype, "bfloat16")

    def test_defaults(self) -> None:
        """Test default values."""
        config = ShardConfig()
        self.assertEqual(config.tp_degree, 1)
        self.assertEqual(config.pp_degree, 1)
        self.assertEqual(config.dtype, "float16")

    def test_to_dict(self) -> None:
        """Test serialization."""
        config = ShardConfig(tp_degree=2, pp_degree=4)
        d = config.to_dict()
        self.assertEqual(d["tp_degree"], 2)
        self.assertEqual(d["pp_degree"], 4)

    def test_from_dict(self) -> None:
        """Test deserialization."""
        data = {"tp_degree": 8, "pp_degree": 2, "dtype": "float32"}
        config = ShardConfig.from_dict(data)
        self.assertEqual(config.tp_degree, 8)
        self.assertEqual(config.dtype, "float32")


class ShardInfoTest(absltest.TestCase):
    """Tests for ShardInfo class."""

    def test_create_shard_info(self) -> None:
        """Test creating shard info."""
        info = ShardInfo(
            file="pp0_tp0.safetensors",
            pp_rank=0,
            tp_rank=0,
            layers=["layers.0", "layers.1"],
            size_bytes=1000000,
            checksum="sha256:abc123",
            tensor_count=42,
        )
        self.assertEqual(info.file, "pp0_tp0.safetensors")
        self.assertEqual(info.tensor_count, 42)

    def test_to_dict(self) -> None:
        """Test serialization."""
        info = ShardInfo(
            file="test.safetensors",
            pp_rank=1,
            tp_rank=2,
            layers=["layer.0"],
            size_bytes=500,
            checksum="sha256:xyz",
        )
        d = info.to_dict()
        self.assertEqual(d["file"], "test.safetensors")
        self.assertEqual(d["pp_rank"], 1)
        self.assertEqual(d["tp_rank"], 2)

    def test_from_dict(self) -> None:
        """Test deserialization."""
        data = {
            "file": "shard.bin",
            "pp_rank": 0,
            "tp_rank": 1,
            "layers": ["a", "b"],
            "size_bytes": 100,
            "checksum": "sha256:abc",
            "tensor_count": 10,
        }
        info = ShardInfo.from_dict(data)
        self.assertEqual(info.file, "shard.bin")
        self.assertEqual(info.layers, ["a", "b"])

    def test_verify_checksum(self) -> None:
        """Test checksum verification."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"test data")
            path = Path(f.name)

        try:
            checksum = compute_file_checksum(path)
            info = ShardInfo(
                file="test",
                pp_rank=0,
                tp_rank=0,
                layers=[],
                size_bytes=9,
                checksum=checksum,
            )
            self.assertTrue(info.verify_checksum(path))

            # Wrong checksum should fail
            info_bad = ShardInfo(
                file="test",
                pp_rank=0,
                tp_rank=0,
                layers=[],
                size_bytes=9,
                checksum="sha256:wrong",
            )
            self.assertFalse(info_bad.verify_checksum(path))
        finally:
            path.unlink()


class ShardManifestTest(absltest.TestCase):
    """Tests for ShardManifest class."""

    def test_create_manifest(self) -> None:
        """Test creating manifest."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        shards = [
            ShardInfo("pp0_tp0.safetensors", 0, 0, [], 100, ""),
            ShardInfo("pp0_tp1.safetensors", 0, 1, [], 100, ""),
            ShardInfo("pp1_tp0.safetensors", 1, 0, [], 100, ""),
            ShardInfo("pp1_tp1.safetensors", 1, 1, [], 100, ""),
        ]
        manifest = ShardManifest(
            model_id="test-model",
            config=config,
            shards=shards,
        )
        self.assertEqual(manifest.model_id, "test-model")
        self.assertEqual(manifest.total_size_bytes, 400)

    def test_to_dict_from_dict(self) -> None:
        """Test round-trip serialization."""
        config = ShardConfig(tp_degree=2, pp_degree=1)
        shards = [
            ShardInfo("s0.safetensors", 0, 0, ["l0"], 50, "sha256:a"),
            ShardInfo("s1.safetensors", 0, 1, ["l1"], 50, "sha256:b"),
        ]
        manifest = ShardManifest(
            model_id="model",
            config=config,
            shards=shards,
            tp_sharding_spec={"q_proj": "row"},
        )

        d = manifest.to_dict()
        restored = ShardManifest.from_dict(d)

        self.assertEqual(restored.model_id, "model")
        self.assertEqual(len(restored.shards), 2)
        self.assertEqual(restored.tp_sharding_spec, {"q_proj": "row"})

    def test_to_json_from_json(self) -> None:
        """Test JSON serialization."""
        config = ShardConfig(tp_degree=1, pp_degree=1)
        manifest = ShardManifest(model_id="test", config=config)

        json_str = manifest.to_json()
        restored = ShardManifest.from_json(json_str)

        self.assertEqual(restored.model_id, "test")

    def test_save_load(self) -> None:
        """Test file save/load."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        manifest = ShardManifest(model_id="save-test", config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "manifest.json"
            manifest.save(path)
            self.assertTrue(path.exists())

            loaded = ShardManifest.load(path)
            self.assertEqual(loaded.model_id, "save-test")

    def test_get_shard_for_rank(self) -> None:
        """Test getting shard by rank."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        shards = [
            ShardInfo("pp0_tp0.safetensors", 0, 0, [], 100, ""),
            ShardInfo("pp0_tp1.safetensors", 0, 1, [], 100, ""),
            ShardInfo("pp1_tp0.safetensors", 1, 0, [], 100, ""),
            ShardInfo("pp1_tp1.safetensors", 1, 1, [], 100, ""),
        ]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        shard = manifest.get_shard_for_rank(1, 0)
        self.assertIsNotNone(shard)
        self.assertEqual(shard.file, "pp1_tp0.safetensors")

        missing = manifest.get_shard_for_rank(5, 0)
        self.assertIsNone(missing)

    def test_get_shards_for_pp_rank(self) -> None:
        """Test getting all shards for a PP stage."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        shards = [
            ShardInfo("pp0_tp0.safetensors", 0, 0, [], 100, ""),
            ShardInfo("pp0_tp1.safetensors", 0, 1, [], 100, ""),
            ShardInfo("pp1_tp0.safetensors", 1, 0, [], 100, ""),
            ShardInfo("pp1_tp1.safetensors", 1, 1, [], 100, ""),
        ]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        pp0_shards = manifest.get_shards_for_pp_rank(0)
        self.assertEqual(len(pp0_shards), 2)

    def test_validate_correct(self) -> None:
        """Test validation passes for correct manifest."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        shards = [
            ShardInfo("pp0_tp0.safetensors", 0, 0, [], 100, ""),
            ShardInfo("pp0_tp1.safetensors", 0, 1, [], 100, ""),
            ShardInfo("pp1_tp0.safetensors", 1, 0, [], 100, ""),
            ShardInfo("pp1_tp1.safetensors", 1, 1, [], 100, ""),
        ]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        errors = manifest.validate()
        self.assertEqual(errors, [])

    def test_validate_missing_shards(self) -> None:
        """Test validation catches missing shards."""
        config = ShardConfig(tp_degree=2, pp_degree=2)
        shards = [ShardInfo("pp0_tp0.safetensors", 0, 0, [], 100, "")]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        errors = manifest.validate()
        self.assertGreater(len(errors), 0)
        self.assertIn("Expected 4 shards", errors[0])

    def test_validate_duplicate_ranks(self) -> None:
        """Test validation catches duplicate ranks."""
        config = ShardConfig(tp_degree=1, pp_degree=2)
        shards = [
            ShardInfo("s1.safetensors", 0, 0, [], 100, ""),
            ShardInfo("s2.safetensors", 0, 0, [], 100, ""),  # Duplicate
        ]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        errors = manifest.validate()
        self.assertTrue(any("Duplicate" in e for e in errors))

    def test_validate_invalid_ranks(self) -> None:
        """Test validation catches out-of-bound ranks."""
        config = ShardConfig(tp_degree=1, pp_degree=1)
        shards = [
            ShardInfo("s1.safetensors", 5, 0, [], 100, ""),  # Invalid pp_rank
        ]
        manifest = ShardManifest(model_id="test", config=config, shards=shards)

        errors = manifest.validate()
        self.assertTrue(any("Invalid pp_rank" in e for e in errors))


class UtilityFunctionsTest(absltest.TestCase):
    """Tests for utility functions."""

    def test_compute_file_checksum(self) -> None:
        """Test file checksum computation."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"hello world")
            path = Path(f.name)

        try:
            checksum = compute_file_checksum(path)
            self.assertTrue(checksum.startswith("sha256:"))
            self.assertEqual(len(checksum), 7 + 64)  # "sha256:" + 64 hex chars
        finally:
            path.unlink()

    def test_create_shard_filename(self) -> None:
        """Test shard filename creation."""
        name = create_shard_filename(0, 0)
        self.assertEqual(name, "pp0_tp0.safetensors")

        name = create_shard_filename(3, 7, extension="bin")
        self.assertEqual(name, "pp3_tp7.bin")

    def test_create_manifest_for_config(self) -> None:
        """Test manifest creation helper."""
        manifest = create_manifest_for_config(
            model_id="test",
            tp_degree=4,
            pp_degree=2,
            dtype="bfloat16",
        )
        self.assertEqual(manifest.model_id, "test")
        self.assertEqual(manifest.config.tp_degree, 4)
        self.assertEqual(manifest.config.pp_degree, 2)
        self.assertEqual(manifest.config.dtype, "bfloat16")
        self.assertEqual(manifest.shards, [])


if __name__ == "__main__":
    absltest.main()

