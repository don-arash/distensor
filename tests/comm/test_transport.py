"""Tests for transport module."""

import socket
import threading

from absl.testing import absltest

from distensor.comm.transport import (
    GrpcTransport,
    InProcessConnection,
    InProcessTransport,
    LocalSocketConnection,
    LocalSocketTransport,
)
from distensor.core.exceptions import CommunicationError
from distensor.proto import common_pb2


class InProcessTransportTest(absltest.TestCase):
    def test_register_and_connect(self) -> None:
        transport = InProcessTransport()
        server_conn = transport.register_endpoint("test://endpoint")
        client_conn = transport.connect("test://endpoint")

        self.assertIsInstance(server_conn, InProcessConnection)
        self.assertIsInstance(client_conn, InProcessConnection)

    def test_send_receive(self) -> None:
        transport = InProcessTransport()
        server_conn = transport.register_endpoint("test://endpoint")
        client_conn = transport.connect("test://endpoint")

        msg = common_pb2.VersionHeader(protocol_version=65536)
        client_conn.send(msg)

        received = server_conn.receive(common_pb2.VersionHeader)
        self.assertEqual(received.protocol_version, 65536)

    def test_bidirectional(self) -> None:
        transport = InProcessTransport()
        server_conn = transport.register_endpoint("test://endpoint")
        client_conn = transport.connect("test://endpoint")

        client_msg = common_pb2.VersionHeader(protocol_version=1)
        client_conn.send(client_msg)

        server_msg = common_pb2.VersionHeader(protocol_version=2)
        server_conn.send(server_msg)

        from_client = server_conn.receive(common_pb2.VersionHeader)
        from_server = client_conn.receive(common_pb2.VersionHeader)

        self.assertEqual(from_client.protocol_version, 1)
        self.assertEqual(from_server.protocol_version, 2)

    def test_connect_unregistered(self) -> None:
        transport = InProcessTransport()
        with self.assertRaises(CommunicationError) as cm:
            transport.connect("test://unknown")
        self.assertIn("not registered", str(cm.exception))

    def test_double_register(self) -> None:
        transport = InProcessTransport()
        transport.register_endpoint("test://endpoint")
        with self.assertRaises(CommunicationError) as cm:
            transport.register_endpoint("test://endpoint")
        self.assertIn("already registered", str(cm.exception))

    def test_close_transport(self) -> None:
        transport = InProcessTransport()
        transport.register_endpoint("test://endpoint")
        transport.close()

        with self.assertRaises(CommunicationError):
            transport.connect("test://endpoint")


class GrpcTransportTest(absltest.TestCase):
    def test_create_insecure(self) -> None:
        transport = GrpcTransport(insecure=True)
        self.assertIsNotNone(transport)
        transport.close()

    def test_create_secure(self) -> None:
        transport = GrpcTransport(insecure=False)
        self.assertIsNotNone(transport)
        transport.close()


class LocalSocketTransportTest(absltest.TestCase):
    def test_connect_to_listening_server(self) -> None:
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        accepted = [None]

        def accept_thread() -> None:
            conn, _ = server_sock.accept()
            accepted[0] = conn

        thread = threading.Thread(target=accept_thread)
        thread.start()

        transport = LocalSocketTransport()
        conn = transport.connect(f"127.0.0.1:{port}")

        thread.join(timeout=5.0)
        self.assertIsNotNone(accepted[0])
        self.assertIsInstance(conn, LocalSocketConnection)

        conn.close()
        accepted[0].close()
        server_sock.close()
        transport.close()

    def test_connect_refused(self) -> None:
        transport = LocalSocketTransport()
        with self.assertRaises(CommunicationError) as cm:
            transport.connect("127.0.0.1:59999")
        self.assertIn("Failed to connect", str(cm.exception))
        transport.close()


if __name__ == "__main__":
    absltest.main()

