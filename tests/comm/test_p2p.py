"""Tests for P2P module."""

import socket
import threading

from absl.testing import absltest

from distensor.comm.p2p import (
    ConnectionType,
    P2PConfig,
    P2PManager,
    PeerConnection,
    discover_public_address,
)
from distensor.core.exceptions import CommunicationError
from distensor.proto import common_pb2


class P2PConfigTest(absltest.TestCase):
    def test_default_values(self) -> None:
        config = P2PConfig()
        self.assertEqual(len(config.stun_servers), 1)
        self.assertIn("stun.l.google.com", config.stun_servers[0])
        self.assertIsNone(config.turn_server)
        self.assertEqual(config.connect_timeout_seconds, 10.0)
        self.assertEqual(config.hole_punch_attempts, 5)

    def test_custom_values(self) -> None:
        config = P2PConfig(
            stun_servers=("stun1.example.com:3478", "stun2.example.com:3478"),
            turn_server="turn.example.com:3478",
            turn_username="user",
            turn_password="pass",
            connect_timeout_seconds=5.0,
            hole_punch_attempts=3,
        )
        self.assertEqual(len(config.stun_servers), 2)
        self.assertEqual(config.turn_server, "turn.example.com:3478")


class ConnectionTypeTest(absltest.TestCase):
    def test_enum_values(self) -> None:
        self.assertEqual(ConnectionType.DIRECT_TCP.value, "direct_tcp")
        self.assertEqual(ConnectionType.HOLE_PUNCHED.value, "hole_punched")
        self.assertEqual(ConnectionType.RELAYED.value, "relayed")


class P2PManagerTest(absltest.TestCase):
    def test_direct_connection(self) -> None:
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

        config = P2PConfig(connect_timeout_seconds=5.0)
        manager = P2PManager(config)

        conn = manager.connect_to_peer("peer1", f"127.0.0.1:{port}")

        thread.join(timeout=5.0)

        self.assertIsInstance(conn, PeerConnection)
        self.assertEqual(conn.peer_id, "peer1")
        self.assertEqual(conn.connection_type, ConnectionType.DIRECT_TCP)

        conn.close()
        accepted[0].close()
        server_sock.close()
        manager.close_all()

    def test_get_connection(self) -> None:
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        def accept_thread() -> None:
            conn, _ = server_sock.accept()
            conn.close()

        thread = threading.Thread(target=accept_thread)
        thread.start()

        manager = P2PManager()
        initial_conn = manager.connect_to_peer("peer1", f"127.0.0.1:{port}")

        thread.join(timeout=5.0)

        retrieved = manager.get_connection("peer1")
        self.assertIs(retrieved, initial_conn)

        missing = manager.get_connection("peer2")
        self.assertIsNone(missing)

        server_sock.close()
        manager.close_all()

    def test_close_peer(self) -> None:
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        def accept_thread() -> None:
            conn, _ = server_sock.accept()
            conn.close()

        thread = threading.Thread(target=accept_thread)
        thread.start()

        manager = P2PManager()
        manager.connect_to_peer("peer1", f"127.0.0.1:{port}")

        thread.join(timeout=5.0)

        manager.close_peer("peer1")
        self.assertIsNone(manager.get_connection("peer1"))

        server_sock.close()
        manager.close_all()

    def test_connection_refused(self) -> None:
        config = P2PConfig(connect_timeout_seconds=1.0)
        manager = P2PManager(config)

        with self.assertRaises(CommunicationError) as cm:
            manager.connect_to_peer("peer1", "127.0.0.1:59998")

        self.assertIn("Failed to connect", str(cm.exception))
        manager.close_all()

    def test_relay_without_turn_config(self) -> None:
        config = P2PConfig(turn_server=None)
        manager = P2PManager(config)

        with self.assertRaises(CommunicationError) as cm:
            manager.relay_through("peer1", "127.0.0.1:3478")

        self.assertIn("TURN server not configured", str(cm.exception))
        manager.close_all()


class PeerConnectionTest(absltest.TestCase):
    def test_send_receive(self) -> None:
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        received_data = [None]

        def server_thread() -> None:
            client, _ = server_sock.accept()
            length_bytes = b""
            while len(length_bytes) < 4:
                length_bytes += client.recv(4 - len(length_bytes))
            import struct

            length = struct.unpack(">I", length_bytes)[0]
            data = b""
            while len(data) < length:
                data += client.recv(length - len(data))
            received_data[0] = data

            response = common_pb2.VersionHeader(protocol_version=2)
            resp_bytes = response.SerializeToString()
            client.sendall(struct.pack(">I", len(resp_bytes)) + resp_bytes)
            client.close()

        thread = threading.Thread(target=server_thread)
        thread.start()

        manager = P2PManager()
        conn = manager.connect_to_peer("peer1", f"127.0.0.1:{port}")

        msg = common_pb2.VersionHeader(protocol_version=1)
        conn.send(msg)

        response = conn.receive(common_pb2.VersionHeader)

        thread.join(timeout=5.0)

        self.assertIsNotNone(received_data[0])
        self.assertEqual(response.protocol_version, 2)

        server_sock.close()
        manager.close_all()


class PeerConnectionConcurrencyTest(absltest.TestCase):
    """Tests for concurrent close() during send()/receive()."""

    def _make_socketpair(self) -> tuple[socket.socket, socket.socket]:
        """Create a connected TCP socket pair with timeouts."""
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]

        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.connect(("127.0.0.1", port))
        peer, _ = server_sock.accept()
        server_sock.close()

        client.settimeout(2.0)
        peer.settimeout(2.0)
        return client, peer

    def test_concurrent_close_during_receive(self) -> None:
        """close() during a blocking receive() raises CommunicationError, not OSError."""
        client, peer = self._make_socketpair()

        conn = PeerConnection(
            peer_id="test",
            connection_type=ConnectionType.DIRECT_TCP,
            sock=client,
            local_addr=client.getsockname(),
            remote_addr=client.getpeername(),
        )

        error = [None]

        def receive_thread() -> None:
            try:
                conn.receive(common_pb2.VersionHeader)
            except CommunicationError as e:
                error[0] = e
            except Exception as e:
                error[0] = e

        t = threading.Thread(target=receive_thread)
        t.start()

        threading.Event().wait(0.1)
        conn.close()

        t.join(timeout=5.0)
        self.assertFalse(t.is_alive(), "receive thread did not exit")
        self.assertIsInstance(error[0], CommunicationError)

        peer.close()

    def test_send_after_close_raises_communication_error(self) -> None:
        """send() on a closed connection raises CommunicationError, not OSError."""
        client, peer = self._make_socketpair()

        conn = PeerConnection(
            peer_id="test",
            connection_type=ConnectionType.DIRECT_TCP,
            sock=client,
            local_addr=client.getsockname(),
            remote_addr=client.getpeername(),
        )

        conn.close()

        msg = common_pb2.VersionHeader(protocol_version=1)
        with self.assertRaises(CommunicationError):
            conn.send(msg)

        peer.close()


class DiscoverPublicAddressTest(absltest.TestCase):
    def test_returns_none_when_stun_unreachable(self) -> None:
        """With a bogus STUN server, should return None (not raise)."""
        result = discover_public_address(
            p2p_port=50053,
            stun_servers=("127.0.0.1:1",),
        )
        self.assertIsNone(result)

    def test_returns_formatted_endpoint_string(self) -> None:
        """When STUN succeeds, should return 'ip:port' string."""
        result = discover_public_address(p2p_port=50053)
        if result is not None:
            parts = result.split(":")
            self.assertEqual(len(parts), 2)
            self.assertTrue(parts[1].isdigit())


if __name__ == "__main__":
    absltest.main()
