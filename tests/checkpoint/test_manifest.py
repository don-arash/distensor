"""Tests for checkpoint manifest."""

from datetime import datetime

from absl.testing import absltest

from distensor.checkpoint.manifest import (
    MANIFEST_VERSION,
    CheckpointManifest,
    ModelCheckpointInfo,
    ShardFileInfo,
    TrainingState,
    compute_checksum,
    create_shard_filename,
    parse_shard_filename,
    verify_checksum,
)
from distensor.checkpoint.storage import CompressionType


class ModelCheckpointInfoTest(absltest.TestCase):
    """Tests for ModelCheckpointInfo dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        info = ModelCheckpointInfo()
        self.assertEqual(info.model_class, "")
        self.assertEqual(info.params_count, 0)
        self.assertEqual(info.pipeline_parallel, 1)
        self.assertEqual(info.tensor_parallel, 1)
        self.assertEqual(info.data_parallel, 1)
        self.assertEqual(info.model_config, {})

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        info = ModelCheckpointInfo(
            model_class="MyModel",
            params_count=1000000,
            pipeline_parallel=4,
            tensor_parallel=2,
            data_parallel=8,
            model_config={"hidden_size": 1024},
        )

        data = info.to_dict()

        self.assertEqual(data["model_class"], "MyModel")
        self.assertEqual(data["params_count"], 1000000)
        self.assertEqual(data["pipeline_parallel"], 4)
        self.assertEqual(data["tensor_parallel"], 2)
        self.assertEqual(data["data_parallel"], 8)
        self.assertEqual(data["model_config"], {"hidden_size": 1024})

    def test_from_dict(self) -> None:
        """Test deserialization from dict."""
        data = {
            "model_class": "TestModel",
            "params_count": 500000,
            "pipeline_parallel": 2,
            "tensor_parallel": 4,
        }

        info = ModelCheckpointInfo.from_dict(data)

        self.assertEqual(info.model_class, "TestModel")
        self.assertEqual(info.params_count, 500000)
        self.assertEqual(info.pipeline_parallel, 2)
        self.assertEqual(info.tensor_parallel, 4)
        self.assertEqual(info.data_parallel, 1)  # Default

    def test_roundtrip(self) -> None:
        """Test serialization roundtrip."""
        original = ModelCheckpointInfo(
            model_class="RoundtripModel",
            params_count=123456,
            pipeline_parallel=8,
        )

        restored = ModelCheckpointInfo.from_dict(original.to_dict())

        self.assertEqual(restored.model_class, original.model_class)
        self.assertEqual(restored.params_count, original.params_count)
        self.assertEqual(restored.pipeline_parallel, original.pipeline_parallel)


class ShardFileInfoTest(absltest.TestCase):
    """Tests for ShardFileInfo dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        info = ShardFileInfo(filename="test.pt")
        self.assertEqual(info.filename, "test.pt")
        self.assertEqual(info.size_bytes, 0)
        self.assertEqual(info.checksum, "")
        self.assertEqual(info.stage_id, 0)
        self.assertEqual(info.tp_rank, 0)
        self.assertEqual(info.dp_rank, 0)
        self.assertEqual(info.param_keys, [])
        self.assertEqual(info.compression, CompressionType.NONE)

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        info = ShardFileInfo(
            filename="model_pp0_tp1.pt",
            size_bytes=1024000,
            checksum="sha256:abc123",
            stage_id=0,
            tp_rank=1,
            param_keys=["layer1.weight", "layer1.bias"],
            compression=CompressionType.GZIP,
        )

        data = info.to_dict()

        self.assertEqual(data["filename"], "model_pp0_tp1.pt")
        self.assertEqual(data["size_bytes"], 1024000)
        self.assertEqual(data["checksum"], "sha256:abc123")
        self.assertEqual(data["stage_id"], 0)
        self.assertEqual(data["tp_rank"], 1)
        self.assertEqual(data["param_keys"], ["layer1.weight", "layer1.bias"])
        self.assertEqual(data["compression"], "gzip")

    def test_from_dict(self) -> None:
        """Test deserialization from dict."""
        data = {
            "filename": "optimizer_pp1_tp0.pt",
            "size_bytes": 2048,
            "compression": "gzip",
        }

        info = ShardFileInfo.from_dict(data)

        self.assertEqual(info.filename, "optimizer_pp1_tp0.pt")
        self.assertEqual(info.size_bytes, 2048)
        self.assertEqual(info.compression, CompressionType.GZIP)


class TrainingStateTest(absltest.TestCase):
    """Tests for TrainingState dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        state = TrainingState()
        self.assertEqual(state.step, 0)
        self.assertEqual(state.epoch, 0)
        self.assertEqual(state.global_step, 0)
        self.assertEqual(state.learning_rate, 0.0)
        self.assertEqual(state.data_loader_state, {})

    def test_to_dict_and_from_dict(self) -> None:
        """Test serialization roundtrip."""
        original = TrainingState(
            step=100,
            epoch=5,
            global_step=500,
            learning_rate=1e-4,
            data_loader_state={"batch_index": 42},
        )

        data = original.to_dict()
        restored = TrainingState.from_dict(data)

        self.assertEqual(restored.step, 100)
        self.assertEqual(restored.epoch, 5)
        self.assertEqual(restored.global_step, 500)
        self.assertEqual(restored.learning_rate, 1e-4)
        self.assertEqual(restored.data_loader_state, {"batch_index": 42})


class CheckpointManifestTest(absltest.TestCase):
    """Tests for CheckpointManifest dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        manifest = CheckpointManifest()
        self.assertEqual(manifest.version, MANIFEST_VERSION)
        self.assertEqual(manifest.step, 0)
        self.assertIsInstance(manifest.created_at, datetime)
        self.assertIsInstance(manifest.model_info, ModelCheckpointInfo)
        self.assertEqual(manifest.shard_files, [])
        self.assertEqual(manifest.optimizer_state_files, [])
        self.assertIsInstance(manifest.training_state, TrainingState)
        self.assertEqual(manifest.metadata, {})

    def test_total_size_bytes(self) -> None:
        """Test total size calculation."""
        manifest = CheckpointManifest(
            shard_files=[
                ShardFileInfo(filename="m1.pt", size_bytes=1000),
                ShardFileInfo(filename="m2.pt", size_bytes=2000),
            ],
            optimizer_state_files=[
                ShardFileInfo(filename="o1.pt", size_bytes=500),
            ],
        )

        self.assertEqual(manifest.total_size_bytes(), 3500)

    def test_num_shards(self) -> None:
        """Test shard count."""
        manifest = CheckpointManifest(
            shard_files=[
                ShardFileInfo(filename="m1.pt"),
                ShardFileInfo(filename="m2.pt"),
            ],
            optimizer_state_files=[
                ShardFileInfo(filename="o1.pt"),
            ],
        )

        self.assertEqual(manifest.num_shards(), 3)

    def test_has_optimizer_state(self) -> None:
        """Test optimizer state detection."""
        manifest_with = CheckpointManifest(
            optimizer_state_files=[ShardFileInfo(filename="o.pt")],
        )
        manifest_without = CheckpointManifest()

        self.assertTrue(manifest_with.has_optimizer_state())
        self.assertFalse(manifest_without.has_optimizer_state())

    def test_to_json_and_from_json(self) -> None:
        """Test JSON serialization roundtrip."""
        original = CheckpointManifest(
            step=1000,
            model_info=ModelCheckpointInfo(
                model_class="TestModel",
                params_count=1000000,
            ),
            shard_files=[
                ShardFileInfo(
                    filename="model_pp0_tp0.pt",
                    size_bytes=1024,
                    checksum="sha256:test",
                ),
            ],
            training_state=TrainingState(step=1000, epoch=10),
            metadata={"user_key": "user_value"},
        )

        json_str = original.to_json()
        restored = CheckpointManifest.from_json(json_str)

        self.assertEqual(restored.step, 1000)
        self.assertEqual(restored.model_info.model_class, "TestModel")
        self.assertEqual(restored.model_info.params_count, 1000000)
        self.assertEqual(len(restored.shard_files), 1)
        self.assertEqual(restored.shard_files[0].filename, "model_pp0_tp0.pt")
        self.assertEqual(restored.training_state.step, 1000)
        self.assertEqual(restored.training_state.epoch, 10)
        self.assertEqual(restored.metadata, {"user_key": "user_value"})

    def test_to_dict(self) -> None:
        """Test dict serialization."""
        manifest = CheckpointManifest(step=42)
        data = manifest.to_dict()

        self.assertEqual(data["step"], 42)
        self.assertEqual(data["version"], MANIFEST_VERSION)
        self.assertIn("created_at", data)
        self.assertIn("model_info", data)
        self.assertIn("shard_files", data)


class ChecksumTest(absltest.TestCase):
    """Tests for checksum utilities."""

    def test_compute_checksum(self) -> None:
        """Test checksum computation."""
        data = b"test data for checksum"
        checksum = compute_checksum(data)

        self.assertTrue(checksum.startswith("sha256:"))
        self.assertEqual(len(checksum), 7 + 64)  # sha256: + 64 hex chars

    def test_compute_checksum_deterministic(self) -> None:
        """Test that checksum is deterministic."""
        data = b"same data"
        checksum1 = compute_checksum(data)
        checksum2 = compute_checksum(data)

        self.assertEqual(checksum1, checksum2)

    def test_verify_checksum_valid(self) -> None:
        """Test verification with valid checksum."""
        data = b"verification test"
        checksum = compute_checksum(data)

        self.assertTrue(verify_checksum(data, checksum))

    def test_verify_checksum_invalid(self) -> None:
        """Test verification with invalid checksum."""
        data = b"verification test"
        wrong_checksum = "sha256:0000000000000000000000000000000000000000000000000000000000000000"

        self.assertFalse(verify_checksum(data, wrong_checksum))


class ShardFilenameTest(absltest.TestCase):
    """Tests for shard filename utilities."""

    def test_create_shard_filename_basic(self) -> None:
        """Test basic filename creation."""
        filename = create_shard_filename("model", 0, 0)
        self.assertEqual(filename, "model_pp0_tp0.safetensors")

    def test_create_shard_filename_with_ranks(self) -> None:
        """Test filename with specific ranks."""
        filename = create_shard_filename("model", 2, 3)
        self.assertEqual(filename, "model_pp2_tp3.safetensors")

    def test_create_shard_filename_with_dp_rank(self) -> None:
        """Test filename with DP rank."""
        filename = create_shard_filename("optimizer", 1, 0, dp_rank=2)
        self.assertEqual(filename, "optimizer_pp1_tp0_dp2.safetensors")

    def test_create_shard_filename_custom_extension(self) -> None:
        """Test filename with custom extension."""
        filename = create_shard_filename("model", 0, 0, extension=".pt")
        self.assertEqual(filename, "model_pp0_tp0.pt")

    def test_parse_shard_filename_basic(self) -> None:
        """Test parsing basic filename."""
        ranks = parse_shard_filename("model_pp2_tp1.safetensors")

        self.assertEqual(ranks["pp_rank"], 2)
        self.assertEqual(ranks["tp_rank"], 1)
        self.assertEqual(ranks["dp_rank"], 0)

    def test_parse_shard_filename_with_dp(self) -> None:
        """Test parsing filename with DP rank."""
        ranks = parse_shard_filename("optimizer_pp0_tp2_dp3.pt")

        self.assertEqual(ranks["pp_rank"], 0)
        self.assertEqual(ranks["tp_rank"], 2)
        self.assertEqual(ranks["dp_rank"], 3)

    def test_parse_shard_filename_no_match(self) -> None:
        """Test parsing filename with no rank info."""
        ranks = parse_shard_filename("random_file.txt")

        self.assertEqual(ranks["pp_rank"], 0)
        self.assertEqual(ranks["tp_rank"], 0)
        self.assertEqual(ranks["dp_rank"], 0)


if __name__ == "__main__":
    absltest.main()
