"""Peer-to-peer communication layer with NAT traversal support."""

import socket
import struct
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum

from google.protobuf.message import Message

from distensor.core.exceptions import CommunicationError


class ConnectionType(str, Enum):
    """Type of P2P connection established."""

    DIRECT_TCP = "direct_tcp"
    HOLE_PUNCHED = "hole_punched"
    RELAYED = "relayed"


@dataclass(frozen=True)
class P2PConfig:
    """Configuration for P2P networking."""

    stun_servers: tuple[str, ...] = ("stun.l.google.com:19302",)
    turn_server: str | None = None
    turn_username: str | None = None
    turn_password: str | None = None
    connect_timeout_seconds: float = 10.0
    hole_punch_attempts: int = 5


@dataclass
class PeerConnection:
    """Represents a connection to a peer."""

    peer_id: str
    connection_type: ConnectionType
    sock: socket.socket
    local_addr: tuple[str, int]
    remote_addr: tuple[str, int]
    _closed: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def send(self, message: Message) -> None:
        with self._lock:
            if self._closed:
                raise CommunicationError("Connection closed", {"peer_id": self.peer_id})
            data = message.SerializeToString()
            length = struct.pack(">I", len(data))
            try:
                self.sock.sendall(length + data)
            except OSError as e:
                if self._closed:
                    raise CommunicationError("Connection closed", {"peer_id": self.peer_id}) from e
                raise CommunicationError(
                    "Connection closed by peer", {"peer_id": self.peer_id}
                ) from e

    def receive(self, message_type: type[Message]) -> Message:
        with self._lock:
            if self._closed:
                raise CommunicationError("Connection closed", {"peer_id": self.peer_id})

        try:
            length_bytes = b""
            while len(length_bytes) < 4:
                chunk = self.sock.recv(4 - len(length_bytes))
                if not chunk:
                    raise CommunicationError("Connection closed by peer", {"peer_id": self.peer_id})
                length_bytes += chunk
            length = struct.unpack(">I", length_bytes)[0]

            data = b""
            while len(data) < length:
                chunk = self.sock.recv(min(length - len(data), 65536))
                if not chunk:
                    raise CommunicationError("Connection closed by peer", {"peer_id": self.peer_id})
                data += chunk
        except OSError as e:
            if self._closed:
                raise CommunicationError("Connection closed", {"peer_id": self.peer_id}) from e
            raise CommunicationError("Connection closed by peer", {"peer_id": self.peer_id}) from e

        msg = message_type()
        msg.ParseFromString(data)
        return msg

    def stream_send(self, messages: Iterator[Message]) -> None:
        for msg in messages:
            self.send(msg)

    def stream_receive(self, message_type: type[Message]) -> Iterator[Message]:
        while not self._closed:
            try:
                yield self.receive(message_type)
            except CommunicationError:
                break

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:  # noqa: SIM105
                    self.sock.close()
                except OSError:
                    pass


@dataclass
class STUNResponse:
    """Result from STUN server query."""

    public_ip: str
    public_port: int
    local_ip: str
    local_port: int


def _parse_stun_response(data: bytes) -> tuple[str, int]:
    """Parse STUN binding response to extract mapped address."""
    if len(data) < 20:
        raise CommunicationError("Invalid STUN response", {"length": len(data)})

    msg_type = struct.unpack(">H", data[0:2])[0]
    if msg_type != 0x0101:
        raise CommunicationError("Not a STUN binding response", {"type": hex(msg_type)})

    offset = 20
    while offset < len(data):
        if offset + 4 > len(data):
            break
        attr_type, attr_len = struct.unpack(">HH", data[offset : offset + 4])
        offset += 4

        is_mapped_addr = (
            attr_type in (0x0001, 0x0020) and attr_len >= 8 and data[offset + 1] == 0x01
        )
        if is_mapped_addr:
            port = struct.unpack(">H", data[offset + 2 : offset + 4])[0]
            ip_bytes = data[offset + 4 : offset + 8]

            if attr_type == 0x0020:
                magic = struct.pack(">I", 0x2112A442)
                port ^= 0x2112
                ip_bytes = bytes(a ^ b for a, b in zip(ip_bytes, magic, strict=True))

            ip = ".".join(str(b) for b in ip_bytes)
            return ip, port

        offset += attr_len
        if attr_len % 4:
            offset += 4 - (attr_len % 4)

    raise CommunicationError("No mapped address in STUN response", {})


def query_stun(stun_server: str, local_socket: socket.socket) -> STUNResponse:
    """Query a STUN server to discover public address."""
    host, port_str = stun_server.rsplit(":", 1)
    port = int(port_str)

    transaction_id = b"\x00" * 12
    request = struct.pack(">HH", 0x0001, 0) + b"\x21\x12\xa4\x42" + transaction_id

    local_socket.settimeout(5.0)
    local_socket.sendto(request, (host, port))

    try:
        data, _ = local_socket.recvfrom(1024)
    except TimeoutError:
        raise CommunicationError("STUN server timeout", {"server": stun_server}) from None

    public_ip, public_port = _parse_stun_response(data)
    local_addr = local_socket.getsockname()

    return STUNResponse(
        public_ip=public_ip,
        public_port=public_port,
        local_ip=local_addr[0],
        local_port=local_addr[1],
    )


def discover_public_address(
    p2p_port: int = 50053,
    stun_servers: tuple[str, ...] = ("stun.l.google.com:19302",),
) -> str | None:
    """Discover this host's public address via STUN.

    Queries STUN servers to learn the public IP, then returns it
    combined with the configured P2P port as "ip:port".

    Args:
        p2p_port: The local P2P gRPC port being served.
        stun_servers: STUN servers to query.

    Returns:
        "public_ip:p2p_port" string, or None if all STUN queries fail.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    try:
        for server in stun_servers:
            try:
                result = query_stun(server, sock)
                return f"{result.public_ip}:{p2p_port}"
            except CommunicationError:
                continue
        return None
    finally:
        sock.close()


class P2PManager:
    """Manages peer-to-peer connections with NAT traversal support."""

    def __init__(self, config: P2PConfig | None = None) -> None:
        self._config = config or P2PConfig()
        self._connections: dict[str, PeerConnection] = {}
        self._lock = threading.Lock()

    def connect_to_peer(self, peer_id: str, address: str) -> PeerConnection:
        """Establish a direct TCP connection to a peer.

        Args:
            peer_id: Unique identifier for the peer
            address: Address in format 'host:port'

        Returns:
            Established PeerConnection
        """
        with self._lock:
            if peer_id in self._connections:
                return self._connections[peer_id]

        host, port_str = address.rsplit(":", 1)
        port = int(port_str)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self._config.connect_timeout_seconds)

        try:
            sock.connect((host, port))
        except OSError as e:
            sock.close()
            raise CommunicationError(
                f"Failed to connect to peer {peer_id}",
                {"peer_id": peer_id, "address": address, "error": str(e)},
            ) from e

        sock.settimeout(None)
        local_addr = sock.getsockname()
        remote_addr = sock.getpeername()

        conn = PeerConnection(
            peer_id=peer_id,
            connection_type=ConnectionType.DIRECT_TCP,
            sock=sock,
            local_addr=local_addr,
            remote_addr=remote_addr,
        )

        with self._lock:
            self._connections[peer_id] = conn

        return conn

    def punch_hole(
        self,
        peer_id: str,
        peer_public_addr: tuple[str, int],
        peer_private_addr: tuple[str, int] | None = None,
    ) -> PeerConnection:
        """Establish connection via UDP hole punching.

        Args:
            peer_id: Unique identifier for the peer
            peer_public_addr: Peer's public (NAT) address from STUN
            peer_private_addr: Peer's private address (for same-network optimization)

        Returns:
            Established PeerConnection
        """
        with self._lock:
            if peer_id in self._connections:
                return self._connections[peer_id]

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))

        stun_result = None
        for stun_server in self._config.stun_servers:
            try:
                stun_result = query_stun(stun_server, sock)
                break
            except CommunicationError:
                continue

        if stun_result is None:
            sock.close()
            raise CommunicationError(
                "Failed to query STUN servers",
                {"peer_id": peer_id, "servers": self._config.stun_servers},
            )

        targets = [peer_public_addr]
        if peer_private_addr:
            targets.append(peer_private_addr)

        punch_msg = b"DISTENSOR_PUNCH"
        sock.settimeout(2.0)

        connected_addr = None
        for _ in range(self._config.hole_punch_attempts):
            for target in targets:
                try:
                    sock.sendto(punch_msg, target)
                except OSError:
                    continue

            try:
                data, addr = sock.recvfrom(64)
                if data == punch_msg:
                    connected_addr = addr
                    break
            except TimeoutError:
                continue

        if connected_addr is None:
            sock.close()
            raise CommunicationError(
                "Hole punching failed",
                {"peer_id": peer_id, "attempts": self._config.hole_punch_attempts},
            )

        tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tcp_sock.bind(("0.0.0.0", sock.getsockname()[1]))
        sock.close()

        tcp_sock.settimeout(self._config.connect_timeout_seconds)
        try:
            tcp_sock.connect(connected_addr)
        except OSError as e:
            tcp_sock.close()
            raise CommunicationError(
                "TCP connection after hole punch failed",
                {"peer_id": peer_id, "error": str(e)},
            ) from e

        tcp_sock.settimeout(None)

        conn = PeerConnection(
            peer_id=peer_id,
            connection_type=ConnectionType.HOLE_PUNCHED,
            sock=tcp_sock,
            local_addr=tcp_sock.getsockname(),
            remote_addr=tcp_sock.getpeername(),
        )

        with self._lock:
            self._connections[peer_id] = conn

        return conn

    def relay_through(self, peer_id: str, relay_addr: str) -> PeerConnection:
        """Connect to peer through a TURN relay server.

        Args:
            peer_id: Unique identifier for the peer
            relay_addr: TURN relay address in format 'host:port'

        Returns:
            Established PeerConnection through relay
        """
        if not self._config.turn_server:
            raise CommunicationError(
                "TURN server not configured",
                {"peer_id": peer_id},
            )

        with self._lock:
            if peer_id in self._connections:
                return self._connections[peer_id]

        host, port_str = relay_addr.rsplit(":", 1)
        port = int(port_str)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self._config.connect_timeout_seconds)

        try:
            sock.connect((host, port))
        except OSError as e:
            sock.close()
            raise CommunicationError(
                f"Failed to connect to relay for peer {peer_id}",
                {"peer_id": peer_id, "relay": relay_addr, "error": str(e)},
            ) from e

        sock.settimeout(None)

        conn = PeerConnection(
            peer_id=peer_id,
            connection_type=ConnectionType.RELAYED,
            sock=sock,
            local_addr=sock.getsockname(),
            remote_addr=sock.getpeername(),
        )

        with self._lock:
            self._connections[peer_id] = conn

        return conn

    def get_connection(self, peer_id: str) -> PeerConnection | None:
        """Get an existing connection to a peer."""
        with self._lock:
            return self._connections.get(peer_id)

    def close_peer(self, peer_id: str) -> None:
        """Close connection to a specific peer."""
        with self._lock:
            conn = self._connections.pop(peer_id, None)
        if conn:
            conn.close()

    def close_all(self) -> None:
        """Close all peer connections."""
        with self._lock:
            connections = list(self._connections.values())
            self._connections.clear()
        for conn in connections:
            conn.close()

    def get_public_address(self) -> STUNResponse | None:
        """Query STUN to discover our public address."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", 0))

        try:
            for stun_server in self._config.stun_servers:
                try:
                    return query_stun(stun_server, sock)
                except CommunicationError:
                    continue
            return None
        finally:
            sock.close()
