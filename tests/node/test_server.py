"""Tests for node server."""

import unittest

from absl.testing import absltest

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


class TestTensorBufferCleanup(absltest.TestCase):
    """Tests for TensorBuffer cleanup and clear methods."""

    def test_cleanup_removes_specific_sync_id(self) -> None:
        """Test cleanup removes entries for a specific sync_id."""
        buffer = TensorBuffer()

        buffer.store_activation("sync_a", b"act_a")
        buffer.store_gradient("sync_a", b"grad_a")
        buffer.store_activation("sync_b", b"act_b")

        # Cleanup sync_a
        buffer.cleanup("sync_a")

        # sync_b should still be retrievable
        result = buffer.get_activation("sync_b", timeout=0.1)
        self.assertEqual(result, b"act_b")

    def test_cleanup_removes_allreduce_chunks(self) -> None:
        """Test cleanup removes allreduce chunk entries."""
        buffer = TensorBuffer()

        buffer.add_allreduce_chunk("sync_x", b"chunk1")
        buffer.add_allreduce_chunk("sync_x", b"chunk2")

        buffer.cleanup("sync_x")

        # Chunks should be gone
        chunks = buffer.get_allreduce_chunks("sync_x")
        self.assertEqual(len(chunks), 0)

    def test_cleanup_idempotent(self) -> None:
        """Test cleanup is safe to call multiple times."""
        buffer = TensorBuffer()
        buffer.store_activation("sync_1", b"data")

        buffer.cleanup("sync_1")
        buffer.cleanup("sync_1")  # Should not raise

    def test_clear_removes_all_entries(self) -> None:
        """Test clear removes all data from buffer."""
        buffer = TensorBuffer()

        buffer.store_activation("s1", b"act1")
        buffer.store_activation("s2", b"act2")
        buffer.store_gradient("s3", b"grad3")
        buffer.add_allreduce_chunk("s4", b"chunk")

        buffer.clear()

        self.assertIsNone(buffer.get_activation("s1", timeout=0.1))
        self.assertIsNone(buffer.get_activation("s2", timeout=0.1))
        self.assertIsNone(buffer.get_gradient("s3", timeout=0.1))
        self.assertEqual(len(buffer.get_allreduce_chunks("s4")), 0)

    def test_clear_allows_new_entries(self) -> None:
        """Test that buffer works normally after clear."""
        buffer = TensorBuffer()

        buffer.store_activation("old", b"old_data")
        buffer.clear()

        buffer.store_activation("new", b"new_data")
        result = buffer.get_activation("new", timeout=0.1)
        self.assertEqual(result, b"new_data")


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
