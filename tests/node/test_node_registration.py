"""Tests for node registration with public endpoint."""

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


if __name__ == "__main__":
    absltest.main()
