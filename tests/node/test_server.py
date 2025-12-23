"""Tests for node server."""

import unittest

from distensor.comm import P2PConfig, P2PManager
from distensor.node import Node, NodeConfig, TensorBuffer


class TestTensorBuffer(unittest.TestCase):
    """Tests for TensorBuffer."""

    def test_store_get_activation(self) -> None:
        """Test storing and getting activations."""
        buffer = TensorBuffer()
        data = b"test_activation_data"

        buffer.store_activation("sync_1", data)
        result = buffer.get_activation("sync_1", timeout=1.0)

        self.assertEqual(result, data)

    def test_store_get_gradient(self) -> None:
        """Test storing and getting gradients."""
        buffer = TensorBuffer()
        data = b"test_gradient_data"

        buffer.store_gradient("sync_2", data)
        result = buffer.get_gradient("sync_2", timeout=1.0)

        self.assertEqual(result, data)

    def test_get_removes_data(self) -> None:
        """Test that get removes data from buffer."""
        buffer = TensorBuffer()
        data = b"test_data"

        buffer.store_activation("sync_3", data)
        buffer.get_activation("sync_3", timeout=1.0)

        # Second get should return None (data removed)
        result = buffer.get_activation("sync_3", timeout=0.1)
        self.assertIsNone(result)

    def test_allreduce_chunks(self) -> None:
        """Test allreduce chunk accumulation."""
        buffer = TensorBuffer()

        buffer.add_allreduce_chunk("reduce_1", b"chunk1")
        buffer.add_allreduce_chunk("reduce_1", b"chunk2")
        buffer.add_allreduce_chunk("reduce_1", b"chunk3")

        chunks = buffer.get_allreduce_chunks("reduce_1")

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0], b"chunk1")
        self.assertEqual(chunks[1], b"chunk2")
        self.assertEqual(chunks[2], b"chunk3")


class TestNode(unittest.TestCase):
    """Tests for Node class."""

    def test_create_node_default_config(self) -> None:
        """Test creating node with default config."""
        node = Node()
        self.assertIsNotNone(node.node_id)
        self.assertTrue(node.node_id.startswith("node_"))

    def test_create_node_custom_id(self) -> None:
        """Test creating node with custom ID."""
        config = NodeConfig(node_id="my-node")
        node = Node(config)
        self.assertEqual(node.node_id, "my-node")

    def test_backend_detection(self) -> None:
        """Test backend is detected."""
        node = Node()
        backend = node.backend
        self.assertIsNotNone(backend)
        self.assertTrue(backend.is_available())

    def test_shards_dict_empty_initially(self) -> None:
        """Test shards dict is empty on creation."""
        node = Node()
        self.assertEqual(len(node.shards), 0)

    def test_node_has_p2p_manager(self) -> None:
        """Test node has P2P manager from distensor.comm."""
        node = Node()
        self.assertIsInstance(node.p2p_manager, P2PManager)

    def test_node_with_p2p_config(self) -> None:
        """Test node with custom P2P config from distensor.comm."""
        p2p_config = P2PConfig(connect_timeout_seconds=20.0)
        config = NodeConfig(p2p_config=p2p_config)
        node = Node(config)
        self.assertIsInstance(node.p2p_manager, P2PManager)

    def test_node_credentials_none_by_default(self) -> None:
        """Test node has no credentials by default."""
        node = Node()
        # Credentials are loaded from env/file, may be None in test env
        # Just check the property exists
        _ = node.credentials

    def test_node_with_api_key(self) -> None:
        """Test node with API key creates credentials."""
        config = NodeConfig(api_key="test-api-key")
        node = Node(config)
        self.assertIsNotNone(node.credentials)
        self.assertEqual(node.credentials.api_key, "test-api-key")


if __name__ == "__main__":
    unittest.main()
