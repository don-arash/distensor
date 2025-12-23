"""Tests for node configuration."""

import unittest

from distensor.comm import P2PConfig, TLSConfig
from distensor.node import NodeConfig, ShardMetadata


class TestNodeConfig(unittest.TestCase):
    """Tests for NodeConfig."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = NodeConfig()
        self.assertEqual(config.hub_endpoint, "localhost:50051")
        self.assertEqual(config.port, 50052)
        self.assertEqual(config.p2p_port, 50053)
        self.assertEqual(config.device, "auto")
        self.assertEqual(config.device_index, 0)
        self.assertAlmostEqual(config.gpu_memory_fraction, 0.9)
        self.assertAlmostEqual(config.heartbeat_interval_seconds, 10.0)
        self.assertIsNone(config.node_id)
        self.assertIsNone(config.tls_config)
        self.assertIsNone(config.p2p_config)
        self.assertTrue(config.insecure)

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = NodeConfig(
            hub_endpoint="hub.example.com:50051",
            node_id="test-node",
            port=60000,
            device="cuda",
            device_index=1,
            gpu_memory_fraction=0.8,
            labels={"env": "test"},
        )
        self.assertEqual(config.hub_endpoint, "hub.example.com:50051")
        self.assertEqual(config.node_id, "test-node")
        self.assertEqual(config.port, 60000)
        self.assertEqual(config.device, "cuda")
        self.assertEqual(config.device_index, 1)
        self.assertAlmostEqual(config.gpu_memory_fraction, 0.8)
        self.assertEqual(config.labels, {"env": "test"})

    def test_config_is_frozen(self) -> None:
        """Test that config is immutable."""
        config = NodeConfig()
        with self.assertRaises(AttributeError):
            config.port = 9999  # type: ignore

    def test_config_with_tls(self) -> None:
        """Test config with TLS configuration from distensor.comm."""
        tls_config = TLSConfig(verify=True)
        config = NodeConfig(
            hub_endpoint="hub.example.com:443",
            tls_config=tls_config,
        )
        self.assertIsNotNone(config.tls_config)
        self.assertFalse(config.insecure)
        self.assertEqual(config.get_tls_config(), tls_config)

    def test_config_with_p2p(self) -> None:
        """Test config with P2P configuration from distensor.comm."""
        p2p_config = P2PConfig(
            stun_servers=("stun.example.com:3478",),
            connect_timeout_seconds=15.0,
        )
        config = NodeConfig(
            hub_endpoint="localhost:50051",
            p2p_config=p2p_config,
        )
        self.assertIsNotNone(config.p2p_config)
        self.assertEqual(config.p2p_config.connect_timeout_seconds, 15.0)

    def test_from_tls_paths(self) -> None:
        """Test creating config from TLS certificate paths."""
        config = NodeConfig.from_tls_paths(
            hub_endpoint="hub.example.com:443",
            ca_path="/path/to/ca.crt",
            port=60000,
        )
        self.assertEqual(config.hub_endpoint, "hub.example.com:443")
        self.assertEqual(config.port, 60000)
        self.assertIsNotNone(config.tls_config)
        self.assertFalse(config.insecure)

    def test_api_key_config(self) -> None:
        """Test config with API key for authentication."""
        config = NodeConfig(
            hub_endpoint="localhost:50051",
            api_key="test-api-key",
        )
        self.assertEqual(config.api_key, "test-api-key")


class TestShardMetadata(unittest.TestCase):
    """Tests for ShardMetadata."""

    def test_default_metadata(self) -> None:
        """Test default metadata values."""
        metadata = ShardMetadata()
        self.assertEqual(metadata.job_id, "")
        self.assertEqual(metadata.stage_id, 0)
        self.assertEqual(metadata.layer_names, [])
        self.assertEqual(metadata.param_count, 0)
        self.assertEqual(metadata.param_bytes, 0)
        self.assertFalse(metadata.is_first_stage)
        self.assertFalse(metadata.is_last_stage)

    def test_custom_metadata(self) -> None:
        """Test custom metadata."""
        metadata = ShardMetadata(
            job_id="job_123",
            stage_id=2,
            layer_names=["layer1", "layer2"],
            param_count=1000000,
            param_bytes=4000000,
            is_first_stage=False,
            is_last_stage=True,
        )
        self.assertEqual(metadata.job_id, "job_123")
        self.assertEqual(metadata.stage_id, 2)
        self.assertEqual(metadata.layer_names, ["layer1", "layer2"])
        self.assertEqual(metadata.param_count, 1000000)
        self.assertEqual(metadata.param_bytes, 4000000)
        self.assertFalse(metadata.is_first_stage)
        self.assertTrue(metadata.is_last_stage)


if __name__ == "__main__":
    unittest.main()
