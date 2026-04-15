"""Tests for P2PConnectionFactory."""

from concurrent import futures

import grpc
from absl.testing import absltest

from distensor.comm.connection_factory import P2PConnectionFactory, PeerEndpoint
from distensor.proto.services_pb2_grpc import (
    P2PServiceServicer,
    add_P2PServiceServicer_to_server,
)


class _DummyP2PService(P2PServiceServicer):
    """Minimal P2P service for connection testing."""

    pass


class PeerEndpointTest(absltest.TestCase):
    def test_private_only(self) -> None:
        ep = PeerEndpoint(private_address="10.0.0.1:50053")
        self.assertEqual(ep.private_address, "10.0.0.1:50053")
        self.assertEqual(ep.public_address, "")

    def test_with_public(self) -> None:
        ep = PeerEndpoint(
            private_address="10.0.0.1:50053",
            public_address="73.42.1.1:50053",
        )
        self.assertEqual(ep.public_address, "73.42.1.1:50053")

    def test_best_address_prefers_public(self) -> None:
        ep = PeerEndpoint(
            private_address="10.0.0.1:50053",
            public_address="73.42.1.1:50053",
        )
        self.assertEqual(ep.best_address, "73.42.1.1:50053")

    def test_best_address_falls_back_to_private(self) -> None:
        ep = PeerEndpoint(private_address="10.0.0.1:50053")
        self.assertEqual(ep.best_address, "10.0.0.1:50053")


class P2PConnectionFactoryTest(absltest.TestCase):
    def test_get_client_manager_direct(self) -> None:
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
        add_P2PServiceServicer_to_server(_DummyP2PService(), server)
        port = server.add_insecure_port("[::]:0")
        server.start()
        try:
            factory = P2PConnectionFactory()
            endpoint = PeerEndpoint(private_address=f"127.0.0.1:{port}")
            manager = factory.get_client_manager("peer1", endpoint)
            self.assertIsNotNone(manager)
            manager2 = factory.get_client_manager("peer1", endpoint)
            self.assertIs(manager, manager2)
        finally:
            factory.close_all()
            server.stop(0)

    def test_close_all(self) -> None:
        factory = P2PConnectionFactory()
        factory.close_all()


if __name__ == "__main__":
    absltest.main()
