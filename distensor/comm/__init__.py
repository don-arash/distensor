"""Communication package for disTensor.

Provides transport abstractions, gRPC clients, P2P networking, and security handling.
"""

from distensor.comm.converters import (
    error_from_proto,
    error_to_proto,
    job_config_from_proto,
    job_config_to_proto,
    parallel_config_from_proto,
    parallel_config_to_proto,
    requirements_from_proto,
    requirements_to_proto,
)
from distensor.comm.grpc_client import (
    CheckpointClient,
    ClientConfig,
    ClientManager,
    JobClient,
    MeshClient,
    P2PClient,
    SyncClient,
    TrainingClient,
    WorkerClient,
)
from distensor.comm.messages import PROTOCOL_VERSION, make_version_header
from distensor.comm.p2p import (
    ConnectionType,
    P2PConfig,
    P2PManager,
    PeerConnection,
    STUNResponse,
)
from distensor.comm.retry import (
    RetryConfig,
    calculate_backoff,
    is_retryable,
    retry_call,
)
from distensor.comm.security import (
    Credentials,
    TLSConfig,
    create_channel_credentials,
    create_insecure_channel,
    create_secure_channel,
    get_auth_metadata,
    load_credentials,
    redact_credentials,
)
from distensor.comm.transport import (
    Connection,
    GrpcConnection,
    GrpcTransport,
    InProcessConnection,
    InProcessTransport,
    LocalSocketConnection,
    LocalSocketTransport,
    Transport,
)

__all__ = [
    "PROTOCOL_VERSION",
    "CheckpointClient",
    "ClientConfig",
    "ClientManager",
    "Connection",
    "ConnectionType",
    "Credentials",
    "GrpcConnection",
    "GrpcTransport",
    "InProcessConnection",
    "InProcessTransport",
    "JobClient",
    "LocalSocketConnection",
    "LocalSocketTransport",
    "MeshClient",
    "P2PClient",
    "P2PConfig",
    "P2PManager",
    "PeerConnection",
    "RetryConfig",
    "STUNResponse",
    "SyncClient",
    "TLSConfig",
    "TrainingClient",
    "Transport",
    "WorkerClient",
    "calculate_backoff",
    "create_channel_credentials",
    "create_insecure_channel",
    "create_secure_channel",
    "error_from_proto",
    "error_to_proto",
    "get_auth_metadata",
    "is_retryable",
    "job_config_from_proto",
    "job_config_to_proto",
    "load_credentials",
    "make_version_header",
    "parallel_config_from_proto",
    "parallel_config_to_proto",
    "redact_credentials",
    "requirements_from_proto",
    "requirements_to_proto",
    "retry_call",
]
