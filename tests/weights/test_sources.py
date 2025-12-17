"""Tests for weight source implementations."""

import tempfile
from pathlib import Path

from absl.testing import absltest

from distensor.weights.manifest import ShardConfig
from distensor.weights.sources import (
    DisTensorSource,
    GCSSource,
    HuggingFaceSource,
    LocalSource,
    S3Source,
    WeightsSource,
    distensor,
    gcs,
    huggingface,
    local,
    s3,
)


class HuggingFaceSourceTest(absltest.TestCase):
    """Tests for HuggingFaceSource."""

    def test_create_source(self) -> None:
        """Test creating HuggingFace source."""
        source = HuggingFaceSource(
            model_id="meta-llama/Llama-3-70B",
            revision="main",
            token="test_token",
        )
        self.assertEqual(source.model_id, "meta-llama/Llama-3-70B")
        self.assertEqual(source.revision, "main")
        self.assertEqual(source.token, "test_token")

    def test_factory_function(self) -> None:
        """Test huggingface factory function."""
        source = huggingface("model_id", revision="v1", token="tok")
        self.assertIsInstance(source, HuggingFaceSource)
        self.assertEqual(source.model_id, "model_id")

    def test_supports_pre_sharding(self) -> None:
        """Test HuggingFace models are not pre-sharded."""
        source = HuggingFaceSource(model_id="test")
        self.assertFalse(source.supports_pre_sharding())

    def test_get_credentials_with_token(self) -> None:
        """Test credentials returned when token present."""
        source = HuggingFaceSource(model_id="test", token="my_token")
        creds = source.get_credentials()
        self.assertIsNotNone(creds)
        self.assertEqual(creds["hf_token"], "my_token")

    def test_get_credentials_no_token(self) -> None:
        """Test no credentials when no token."""
        source = HuggingFaceSource(model_id="test")
        self.assertIsNone(source.get_credentials())

    def test_to_dict(self) -> None:
        """Test serialization hides token."""
        source = HuggingFaceSource(model_id="test", token="secret")
        d = source.to_dict()
        self.assertEqual(d["source_type"], "huggingface")
        self.assertEqual(d["model_id"], "test")
        self.assertTrue(d["has_token"])
        self.assertNotIn("secret", str(d))

    def test_get_shard_url(self) -> None:
        """Test shard URL generation."""
        source = HuggingFaceSource(model_id="org/model", revision="v2")
        config = ShardConfig(tp_degree=2, pp_degree=2)
        url = source.get_shard_url(0, 1, config)
        self.assertIn("huggingface.co", url)
        self.assertIn("org/model", url)
        self.assertIn("v2", url)


class S3SourceTest(absltest.TestCase):
    """Tests for S3Source."""

    def test_create_source(self) -> None:
        """Test creating S3 source."""
        source = S3Source(
            bucket="my-bucket",
            prefix="models/llama",
            region="us-west-2",
            profile="ml-profile",
        )
        self.assertEqual(source.bucket, "my-bucket")
        self.assertEqual(source.prefix, "models/llama")

    def test_factory_function(self) -> None:
        """Test s3 factory function parses path."""
        source = s3("my-bucket/models/weights", region="eu-west-1")
        self.assertEqual(source.bucket, "my-bucket")
        self.assertEqual(source.prefix, "models/weights")
        self.assertEqual(source.region, "eu-west-1")

    def test_factory_function_no_prefix(self) -> None:
        """Test s3 factory with bucket only."""
        source = s3("just-bucket")
        self.assertEqual(source.bucket, "just-bucket")
        self.assertEqual(source.prefix, "")

    def test_supports_pre_sharding(self) -> None:
        """Test S3 sources can be pre-sharded."""
        source = S3Source(bucket="b", prefix="p")
        self.assertTrue(source.supports_pre_sharding())

    def test_get_shard_url(self) -> None:
        """Test shard URL generation."""
        source = S3Source(bucket="bucket", prefix="prefix")
        config = ShardConfig(tp_degree=4, pp_degree=2)
        url = source.get_shard_url(1, 2, config)
        self.assertEqual(url, "s3://bucket/prefix/pp1_tp2.safetensors")

    def test_to_dict(self) -> None:
        """Test serialization."""
        source = S3Source(bucket="b", prefix="p", region="r", profile="pr")
        d = source.to_dict()
        self.assertEqual(d["source_type"], "s3")
        self.assertEqual(d["bucket"], "b")


class GCSSourceTest(absltest.TestCase):
    """Tests for GCSSource."""

    def test_create_source(self) -> None:
        """Test creating GCS source."""
        source = GCSSource(bucket="gs-bucket", prefix="models", project="my-project")
        self.assertEqual(source.bucket, "gs-bucket")
        self.assertEqual(source.project, "my-project")

    def test_factory_function(self) -> None:
        """Test gcs factory function."""
        source = gcs("bucket/path/to/model", project="proj")
        self.assertEqual(source.bucket, "bucket")
        self.assertEqual(source.prefix, "path/to/model")
        self.assertEqual(source.project, "proj")

    def test_supports_pre_sharding(self) -> None:
        """Test GCS sources can be pre-sharded."""
        source = GCSSource(bucket="b", prefix="p")
        self.assertTrue(source.supports_pre_sharding())

    def test_get_shard_url(self) -> None:
        """Test shard URL generation."""
        source = GCSSource(bucket="bucket", prefix="models")
        config = ShardConfig(tp_degree=2, pp_degree=4)
        url = source.get_shard_url(3, 1, config)
        self.assertEqual(url, "gs://bucket/models/pp3_tp1.safetensors")


class LocalSourceTest(absltest.TestCase):
    """Tests for LocalSource."""

    def test_create_source(self) -> None:
        """Test creating local source."""
        source = LocalSource(path=Path("/tmp/weights"))
        self.assertEqual(source.path, Path("/tmp/weights"))

    def test_factory_function(self) -> None:
        """Test local factory function."""
        source = local("/path/to/weights")
        self.assertIsInstance(source, LocalSource)
        self.assertEqual(source.path, Path("/path/to/weights"))

    def test_string_path_converted(self) -> None:
        """Test string path is converted to Path."""
        source = LocalSource(path="/tmp/test")  # type: ignore
        self.assertIsInstance(source.path, Path)

    def test_no_credentials(self) -> None:
        """Test local source has no credentials."""
        source = LocalSource(path=Path("/tmp"))
        self.assertIsNone(source.get_credentials())

    def test_supports_pre_sharding_false(self) -> None:
        """Test pre-sharding detection with no shards."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = LocalSource(path=Path(tmpdir))
            self.assertFalse(source.supports_pre_sharding())

    def test_supports_pre_sharding_true(self) -> None:
        """Test pre-sharding detection with shards."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            (path / "pp0_tp0.safetensors").touch()
            source = LocalSource(path=path)
            self.assertTrue(source.supports_pre_sharding())

    def test_get_shard_url_pre_sharded(self) -> None:
        """Test shard URL for pre-sharded local source."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            (path / "pp0_tp1.safetensors").touch()
            source = LocalSource(path=path)
            config = ShardConfig(tp_degree=2, pp_degree=1)
            url = source.get_shard_url(0, 1, config)
            self.assertIn("pp0_tp1.safetensors", url)

    def test_get_config(self) -> None:
        """Test config loading from local file."""
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            config_data = {"hidden_size": 4096, "num_layers": 32}
            with (path / "config.json").open("w") as f:
                json.dump(config_data, f)

            source = LocalSource(path=path)
            config = source.get_config()
            self.assertEqual(config["hidden_size"], 4096)

    def test_get_config_not_found(self) -> None:
        """Test config error when not found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            source = LocalSource(path=Path(tmpdir))
            with self.assertRaises(FileNotFoundError):
                source.get_config()


class DisTensorSourceTest(absltest.TestCase):
    """Tests for DisTensorSource."""

    def test_create_source(self) -> None:
        """Test creating DisTensor source."""
        source = DisTensorSource(model_id="llama-70b-tp4pp4")
        self.assertEqual(source.model_id, "llama-70b-tp4pp4")

    def test_factory_function(self) -> None:
        """Test distensor factory function."""
        source = distensor("model-id", cache_url="https://custom.cache")
        self.assertIsInstance(source, DisTensorSource)
        self.assertEqual(source.cache_url, "https://custom.cache")

    def test_supports_pre_sharding(self) -> None:
        """Test DisTensor sources are always pre-sharded."""
        source = DisTensorSource(model_id="test")
        self.assertTrue(source.supports_pre_sharding())

    def test_get_shard_url(self) -> None:
        """Test shard URL generation."""
        source = DisTensorSource(model_id="llama-70b")
        config = ShardConfig(tp_degree=4, pp_degree=2)
        url = source.get_shard_url(1, 3, config)
        self.assertIn("cache.distensor.dev", url)
        self.assertIn("llama-70b", url)
        self.assertIn("tp4_pp2", url)
        self.assertIn("pp1_tp3.safetensors", url)

    def test_custom_cache_url(self) -> None:
        """Test custom cache URL."""
        source = DisTensorSource(model_id="test", cache_url="https://my.cache")
        config = ShardConfig(tp_degree=1, pp_degree=1)
        url = source.get_shard_url(0, 0, config)
        self.assertIn("my.cache", url)


class WeightsSourceFromDictTest(absltest.TestCase):
    """Tests for WeightsSource.from_dict deserialization."""

    def test_from_dict_huggingface(self) -> None:
        """Test deserializing HuggingFace source."""
        data = {
            "source_type": "huggingface",
            "model_id": "org/model",
            "revision": "v1",
            "token": "tok",
        }
        source = WeightsSource.from_dict(data)
        self.assertIsInstance(source, HuggingFaceSource)
        self.assertEqual(source.model_id, "org/model")

    def test_from_dict_s3(self) -> None:
        """Test deserializing S3 source."""
        data = {
            "source_type": "s3",
            "bucket": "b",
            "prefix": "p",
            "region": "r",
        }
        source = WeightsSource.from_dict(data)
        self.assertIsInstance(source, S3Source)

    def test_from_dict_gcs(self) -> None:
        """Test deserializing GCS source."""
        data = {
            "source_type": "gcs",
            "bucket": "b",
            "prefix": "p",
        }
        source = WeightsSource.from_dict(data)
        self.assertIsInstance(source, GCSSource)

    def test_from_dict_local(self) -> None:
        """Test deserializing local source."""
        data = {
            "source_type": "local",
            "path": "/tmp/test",
        }
        source = WeightsSource.from_dict(data)
        self.assertIsInstance(source, LocalSource)

    def test_from_dict_distensor(self) -> None:
        """Test deserializing disTensor source."""
        data = {
            "source_type": "distensor",
            "model_id": "test",
        }
        source = WeightsSource.from_dict(data)
        self.assertIsInstance(source, DisTensorSource)

    def test_from_dict_unknown(self) -> None:
        """Test error on unknown source type."""
        data = {"source_type": "unknown"}
        with self.assertRaises(ValueError):
            WeightsSource.from_dict(data)


if __name__ == "__main__":
    absltest.main()

