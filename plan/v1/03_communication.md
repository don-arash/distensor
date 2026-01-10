# Plan 03: Communication Layer - gRPC Client & P2P Foundation

## Overview

Implement the communication infrastructure that enables the Python library to interact with the coordinator server and establish peer-to-peer connections for tensor parallel operations. This layer abstracts transport details from higher-level modules.

---

## Objectives

1. Implement the gRPC client for server communication
2. Design the P2P connection manager for worker-to-worker communication
3. Create transport abstractions that work across all modes
4. Handle connection lifecycle, retries, and error recovery
5. Implement secure communication (TLS)

---

## Deliverables

### D3.1: Communication Module Structure

```
distensor/
└── comm/
    ├── __init__.py           # Public exports
    ├── grpc_client.py        # Server communication
    ├── p2p.py                # Peer-to-peer layer
    ├── transport.py          # Transport abstractions
    ├── security.py           # TLS/mTLS handling
    ├── retry.py              # Retry policies
    └── messages.py           # Message helpers (from proto)
```

### D3.2: Transport Abstraction (`transport.py`)

**Design Choice:** Abstract transport layer to support:
- Real gRPC (production/sandbox)
- In-process queues (local mode)
- Local sockets (local_distributed/local_workers)

**Abstract Base Class: `Transport`**
- `connect(endpoint) -> Connection`
- `listen(address) -> Server`
- `close()`

**Connection Interface:**
- `send(message) -> None`
- `receive() -> Message`
- `stream_send(messages: Iterator) -> None`
- `stream_receive() -> Iterator[Message]`

**Mode-Specific Implementations:**
- `GrpcTransport` - Real gRPC over network
- `InProcessTransport` - Thread-safe queues (local mode)
- `LocalSocketTransport` - Unix sockets (local_distributed)

### D3.3: gRPC Client (`grpc_client.py`)

**Client Manager:**
- Singleton pattern per session
- Lazy connection establishment
- Connection pooling for multiple services
- Automatic reconnection on transient failures

**Service Clients:**
- `MeshClient` - Wraps MeshService stub
- `JobClient` - Wraps JobService stub
- `TrainingClient` - Wraps TrainingService stub
- `CheckpointClient` - Wraps CheckpointService stub

**Client Design:**
- Each client wraps a gRPC stub
- Converts protobuf messages to/from Python dataclasses
- Handles timeout configuration
- Adds request metadata (auth token, request ID, version)

**Connection Configuration:**
- `endpoint: str` - Server address
- `timeout_seconds: float` - Default timeout
- `max_retries: int` - Retry count for transient errors
- `keepalive_seconds: int` - Connection keepalive

### D3.4: P2P Communication (`p2p.py`)

**Purpose:** Direct worker-to-worker communication for tensor parallel operations where low latency is critical.

**P2P Manager:**
- Establish direct connections to peer workers
- NAT traversal support (STUN/TURN integration points)
- Connection state management
- Bandwidth measurement utilities

**Design Choice:** P2P is optional and mode-dependent:
- `local` mode: Not used (simulated)
- `local_distributed`: Local TCP connections
- `production`: Full NAT traversal

**Connection Types:**
- `DirectTCP` - When both peers have public IPs
- `HolePunched` - NAT traversal via STUN
- `Relayed` - Fallback via TURN relay

**P2P Message Types:**
- Tensor data transfer (large, streaming)
- Collective operation coordination (small, latency-sensitive)
- Health pings

**Design for TP Groups:**
- TP groups need lowest latency
- Maintain persistent connections within TP group
- Connection topology follows TP group assignment

### D3.5: Security Layer (`security.py`)

**TLS Configuration:**
- TLS 1.3 minimum
- Certificate validation
- Server certificate pinning (optional, for high security)

**Authentication:**
- API key in request metadata
- Token refresh handling
- mTLS for worker ↔ server (future)

**Credential Management:**
- Secure credential storage
- Environment variable support (`DISTENSOR_API_KEY`)
- Credential file support (`~/.distensor/credentials`)

**Design Choice:** 
- Credentials never logged or included in error messages
- Clear separation between auth errors and other errors

### D3.6: Retry Policy (`retry.py`)

**Retry Configuration:**
- `max_retries: int` - Maximum retry attempts
- `base_delay_seconds: float` - Initial backoff delay
- `max_delay_seconds: float` - Maximum backoff delay
- `exponential_base: float` - Backoff multiplier
- `jitter: bool` - Add randomness to prevent thundering herd

**Retryable Errors:**
- `UNAVAILABLE` - Server temporarily unavailable
- `RESOURCE_EXHAUSTED` - Rate limited
- `DEADLINE_EXCEEDED` - Timeout (with idempotency check)

**Non-Retryable Errors:**
- `INVALID_ARGUMENT` - Bad request
- `NOT_FOUND` - Resource doesn't exist
- `PERMISSION_DENIED` - Auth failure
- `FAILED_PRECONDITION` - State violation

**Idempotency:**
- Retry-safe operations marked explicitly
- Request IDs for deduplication
- Non-idempotent operations get single attempt

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **User Owns Training Loop** | Communication is transparent; user doesn't manage connections |
| **Layered Control** | Transport abstraction supports all modes transparently |
| **System Keeps Job Alive** | Automatic reconnection and retry handling |

---

## Mode Behavior Matrix

| Mode | Server Comm | P2P | Transport |
|------|-------------|-----|-----------|
| `local` | In-process mock | None | InProcessTransport |
| `local_distributed` | In-process mock | Local TCP | LocalSocketTransport |
| `local_workers` | Local gRPC | Local TCP | GrpcTransport (localhost) |
| `sandbox` | Cloud gRPC | NAT traversal | GrpcTransport |
| `production` | Cloud gRPC | NAT traversal | GrpcTransport |

---

## Dependencies

- **External:** grpcio, grpcio-tools
- **Internal:** 
  - Plan 01 (core/session for mode, core/exceptions)
  - Plan 02 (proto definitions)

---

## Error Handling Strategy

**Connection Errors:**
- Wrap in `CommunicationError` with details
- Include endpoint, error code, retry count
- Actionable messages ("Server unavailable, retrying in 5s...")

**Protocol Errors:**
- Version mismatch → clear upgrade instructions
- Invalid response → include response summary in error

**Timeout Handling:**
- Configurable per-operation timeouts
- Separate connect timeout from operation timeout
- Long-running operations use streaming with heartbeats

---

## Testing Strategy

**Note:** Prefer validating “real network” behaviors (reconnects, partitions, timeouts) in the Docker sandbox mesh from Plan 03.5 (compose by default; swarm optional), not just in-process mocks.

1. **Unit Tests:**
   - Retry policy behavior
   - Transport abstraction contracts
   - Message serialization

2. **Integration Tests:**
   - gRPC client against mock server
   - P2P connection establishment (local)
   - TLS handshake

3. **Chaos Tests:**
   - Network partition handling
   - Server restart during operation
   - Timeout behavior

---

## Open Source Considerations

- Transport abstraction enables custom implementations
- Clear documentation for self-hosted deployments
- Example mock server for testing custom clients
- Network debugging tools (connection status, latency measurement)

---

## Success Criteria

1. All mode transports work correctly
2. Retry policy handles transient failures
3. TLS connections established and validated
4. P2P connections work for local modes
5. Error messages are actionable and clear
6. No credentials exposed in logs or errors

