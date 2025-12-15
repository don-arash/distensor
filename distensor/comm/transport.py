"""Transport abstraction layer for different communication backends."""

import queue
import socket
import struct
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field

import grpc
from google.protobuf.message import Message

from distensor.comm.security import (
    TLSConfig,
    create_insecure_channel,
    create_secure_channel,
)
from distensor.core.exceptions import CommunicationError


class Connection(ABC):
    """Abstract connection interface."""

    @abstractmethod
    def send(self, message: Message) -> None:
        """Send a single message."""

    @abstractmethod
    def receive(self, message_type: type[Message]) -> Message:
        """Receive a single message."""

    @abstractmethod
    def stream_send(self, messages: Iterator[Message]) -> None:
        """Send a stream of messages."""

    @abstractmethod
    def stream_receive(self, message_type: type[Message]) -> Iterator[Message]:
        """Receive a stream of messages."""

    @abstractmethod
    def close(self) -> None:
        """Close the connection."""


class Transport(ABC):
    """Abstract transport layer."""

    @abstractmethod
    def connect(self, endpoint: str) -> Connection:
        """Establish a connection to an endpoint."""

    @abstractmethod
    def close(self) -> None:
        """Close all transport resources."""


# --- gRPC Transport ---


@dataclass
class GrpcConnection(Connection):
    """gRPC-based connection wrapper."""

    channel: grpc.Channel
    _closed: bool = field(default=False, init=False)

    def send(self, message: Message) -> None:  # noqa: ARG002
        raise CommunicationError(
            "Direct send not supported on gRPC connection; use service stubs",
            {"hint": "Use ClientManager for service calls"},
        )

    def receive(self, message_type: type[Message]) -> Message:  # noqa: ARG002
        raise CommunicationError(
            "Direct receive not supported on gRPC connection; use service stubs",
            {"hint": "Use ClientManager for service calls"},
        )

    def stream_send(self, messages: Iterator[Message]) -> None:  # noqa: ARG002
        raise CommunicationError(
            "Direct stream_send not supported; use service stubs",
            {"hint": "Use ClientManager for streaming calls"},
        )

    def stream_receive(self, message_type: type[Message]) -> Iterator[Message]:  # noqa: ARG002
        raise CommunicationError(
            "Direct stream_receive not supported; use service stubs",
            {"hint": "Use ClientManager for streaming calls"},
        )

    def close(self) -> None:
        if not self._closed:
            self.channel.close()
            self._closed = True


class GrpcTransport(Transport):
    """gRPC transport for network communication."""

    def __init__(
        self,
        tls_config: TLSConfig | None = None,
        insecure: bool = False,
    ) -> None:
        self._tls_config = tls_config
        self._insecure = insecure
        self._connections: list[GrpcConnection] = []
        self._lock = threading.Lock()

    def connect(self, endpoint: str) -> GrpcConnection:
        if self._insecure:
            channel = create_insecure_channel(endpoint)
        else:
            channel = create_secure_channel(endpoint, self._tls_config)

        conn = GrpcConnection(channel=channel)
        with self._lock:
            self._connections.append(conn)
        return conn

    def close(self) -> None:
        with self._lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()


# --- In-Process Transport ---


@dataclass
class InProcessConnection(Connection):
    """Thread-safe queue-based connection for local mode."""

    send_queue: queue.Queue[bytes]
    recv_queue: queue.Queue[bytes]
    _closed: bool = field(default=False, init=False)

    def send(self, message: Message) -> None:
        if self._closed:
            raise CommunicationError("Connection closed", {})
        self.send_queue.put(message.SerializeToString())

    def receive(self, message_type: type[Message]) -> Message:
        if self._closed:
            raise CommunicationError("Connection closed", {})
        try:
            data = self.recv_queue.get(timeout=30.0)
        except queue.Empty:
            raise CommunicationError("Receive timeout", {"timeout": 30.0})  # noqa: B904
        msg = message_type()
        msg.ParseFromString(data)
        return msg

    def stream_send(self, messages: Iterator[Message]) -> None:
        for msg in messages:
            self.send(msg)

    def stream_receive(self, message_type: type[Message]) -> Iterator[Message]:
        while not self._closed:
            try:
                data = self.recv_queue.get(timeout=1.0)
                msg = message_type()
                msg.ParseFromString(data)
                yield msg
            except queue.Empty:
                continue

    def close(self) -> None:
        self._closed = True


class InProcessTransport(Transport):
    """In-process queue transport for local mode."""

    def __init__(self) -> None:
        self._endpoints: dict[str, tuple[queue.Queue[bytes], queue.Queue[bytes]]] = {}
        self._lock = threading.Lock()

    def register_endpoint(self, endpoint: str) -> InProcessConnection:
        """Register a new endpoint and return the server-side connection."""
        with self._lock:
            if endpoint in self._endpoints:
                raise CommunicationError(
                    f"Endpoint already registered: {endpoint}",
                    {"endpoint": endpoint},
                )
            client_to_server: queue.Queue[bytes] = queue.Queue()
            server_to_client: queue.Queue[bytes] = queue.Queue()
            self._endpoints[endpoint] = (client_to_server, server_to_client)
            return InProcessConnection(
                send_queue=server_to_client,
                recv_queue=client_to_server,
            )

    def connect(self, endpoint: str) -> InProcessConnection:
        with self._lock:
            if endpoint not in self._endpoints:
                raise CommunicationError(
                    f"Endpoint not registered: {endpoint}",
                    {"endpoint": endpoint},
                )
            client_to_server, server_to_client = self._endpoints[endpoint]
            return InProcessConnection(
                send_queue=client_to_server,
                recv_queue=server_to_client,
            )

    def close(self) -> None:
        with self._lock:
            self._endpoints.clear()


# --- Local Socket Transport ---


def _send_length_prefixed(sock: socket.socket, data: bytes) -> None:
    """Send data with 4-byte length prefix."""
    length = struct.pack(">I", len(data))
    sock.sendall(length + data)


def _recv_length_prefixed(sock: socket.socket) -> bytes:
    """Receive length-prefixed data."""
    length_bytes = b""
    while len(length_bytes) < 4:
        chunk = sock.recv(4 - len(length_bytes))
        if not chunk:
            raise CommunicationError("Connection closed", {})
        length_bytes += chunk
    length = struct.unpack(">I", length_bytes)[0]

    data = b""
    while len(data) < length:
        chunk = sock.recv(min(length - len(data), 65536))
        if not chunk:
            raise CommunicationError("Connection closed", {})
        data += chunk
    return data


@dataclass
class LocalSocketConnection(Connection):
    """Unix socket or TCP connection for local distributed mode."""

    sock: socket.socket
    _closed: bool = field(default=False, init=False)

    def send(self, message: Message) -> None:
        if self._closed:
            raise CommunicationError("Connection closed", {})
        _send_length_prefixed(self.sock, message.SerializeToString())

    def receive(self, message_type: type[Message]) -> Message:
        if self._closed:
            raise CommunicationError("Connection closed", {})
        data = _recv_length_prefixed(self.sock)
        msg = message_type()
        msg.ParseFromString(data)
        return msg

    def stream_send(self, messages: Iterator[Message]) -> None:
        for msg in messages:
            self.send(msg)

    def stream_receive(self, message_type: type[Message]) -> Iterator[Message]:
        while not self._closed:
            try:
                msg = self.receive(message_type)
                yield msg
            except CommunicationError:
                break

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:  # noqa: SIM105
                self.sock.close()
            except OSError:
                pass


class LocalSocketTransport(Transport):
    """Local TCP socket transport for local_distributed mode."""

    def __init__(self) -> None:
        self._connections: list[LocalSocketConnection] = []
        self._lock = threading.Lock()

    def connect(self, endpoint: str) -> LocalSocketConnection:
        """Connect to endpoint in format 'host:port' or '/path/to/socket'."""
        try:
            if endpoint.startswith("/"):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(endpoint)
            else:
                host, port_str = endpoint.rsplit(":", 1)
                port = int(port_str)
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((host, port))
        except OSError as e:
            raise CommunicationError(
                f"Failed to connect to {endpoint}",
                {"endpoint": endpoint, "error": str(e)},
            ) from e

        conn = LocalSocketConnection(sock=sock)
        with self._lock:
            self._connections.append(conn)
        return conn

    def close(self) -> None:
        with self._lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()

