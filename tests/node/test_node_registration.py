"""Tests for node registration with public endpoint."""

from unittest import mock

from absl.testing import absltest

from distensor.hub.config import NodeInfo


class NodeInfoPublicEndpointTest(absltest.TestCase):
    def test_default_public_endpoint_is_empty(self) -> None:
        info = NodeInfo(node_id="n1", endpoint="host:50052")
        self.assertEqual(info.public_endpoint, "")

    def test_public_endpoint_stored(self) -> None:
        info = NodeInfo(
            node_id="n1",
            endpoint="host:50052",
            public_endpoint="73.42.1.1:50053",
        )
        self.assertEqual(info.public_endpoint, "73.42.1.1:50053")


class NodeSTUNDiscoveryTest(absltest.TestCase):
    def test_discover_public_address_called_at_init(self) -> None:
        """Node.__init__ should call discover_public_address and store result."""
        from distensor.node.config import NodeConfig
        from distensor.node.server import Node

        with mock.patch(
            "distensor.node.server.discover_public_address",
            return_value="73.42.1.1:50053",
        ):
            config = NodeConfig(hub_endpoint="localhost:50051", device="cpu")
            node = Node(config)
            self.assertEqual(node._public_endpoint, "73.42.1.1:50053")

    def test_public_endpoint_empty_on_stun_failure(self) -> None:
        """Node should proceed with empty public_endpoint when STUN fails."""
        from distensor.node.config import NodeConfig
        from distensor.node.server import Node

        with mock.patch(
            "distensor.node.server.discover_public_address",
            return_value=None,
        ):
            config = NodeConfig(hub_endpoint="localhost:50051", device="cpu")
            node = Node(config)
            self.assertEqual(node._public_endpoint, "")


if __name__ == "__main__":
    absltest.main()
