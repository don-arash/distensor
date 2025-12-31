# Protocol Definitions (`distensor.proto`)

This package contains the [Protocol Buffers](https://protobuf.dev/) definitions and generated Python code for the disTensor system. It defines the contract for communication between the Hub (coordinator) and Nodes (workers), as well as internal data structures for configuration, checkpointing, and synchronization.

## Directory Structure

| File | Purpose | Key Messages |
|------|---------|--------------|
| `auth.proto` | Authentication & Sessions | `ValidateKeyRequest`, `CreateSessionRequest` |
| `checkpoint.proto` | Checkpoint Management | `SaveCheckpointRequest`, `CheckpointManifest`, `ShardLocation` |
| `common.proto` | Shared Data Types | `VersionHeader`, `Error`, `TensorMetadata`, `Timestamp` |
| `config.proto` | Job & Mesh Configuration | `ParallelConfig`, `ShardingConfig`, `PartitionPlan` |
| `mesh.proto` | Mesh Discovery & Feasibility | `NodeRegistration`, `MeshInfo`, `FeasibleConfig` |
| `services.proto` | gRPC Service Definitions | `MeshService`, `JobService`, `WorkerService`, `P2PService` |
| `sync.proto` | Synchronization & Topology | `SyncEvent`, `P2PTensorTransfer`, `TopologyResponse` |
| `training.proto` | Training Loop & Metrics | `ForwardBackwardRequest`, `LossResult`, `Diagnostics` |
| `worker.proto` | Worker Control Plane | `PipelineCommand`, `HeartbeatRequest`, `OptimizerConfig` |

## Design Choices

### 1. Versioning
Every request and response message includes a `VersionHeader`. This allows the system to:
- Detect protocol mismatches between Hub and Nodes.
- Support graceful upgrades and backward compatibility checks.
- Reject requests from incompatible clients early.

### 2. Standardization via `common.proto`
Core types used across multiple subsystems are centralized in `common.proto`. This ensures consistency for:
- **Errors**: A structured `Error` type with `ErrorCode` enum and detail map.
- **Identity**: Standardized `JobId`, `WorkerId`.
- **Time**: `Timestamp` and `Duration` for precise timing.
- **Tensors**: `TensorMetadata` for describing shapes and dtypes without the data.

### 3. Service Separation
Services are logically split to allow for modular deployment and scaling:
- **Control Plane (`MeshService`, `JobService`)**: Handles discovery, scheduling, and high-level orchestration.
- **Data Plane (`WorkerService`, `P2PService`)**: Handles heavy lifting—execution, tensor transfer, and synchronization.
- **Telemetry (`TrainingService`, `SyncService`)**: Handles observability, metrics streaming, and diagnostics.

### 4. Streaming for Performance
Bidirectional streaming is used for latency-sensitive or high-throughput paths:
- **Pipeline Execution**: `WorkerService.ExecuteCommand` streams commands and results to minimize connection overhead during training steps.
- **P2P Communication**: `P2PService.AllReduceStream` allows for continuous tensor exchange between workers.
- **Heartbeats**: `WorkerService.StreamHeartbeat` maintains long-lived connections for instant failure detection.

## Production Implications

### Regeneration
**Do not modify the generated `*_pb2.py` or `*_pb2_grpc.py` files directly.**
All changes must be made to the `.proto` files. To regenerate the Python code:

```bash
make proto
```

This command runs `protoc` (via `grpcio-tools`) and places the output in this directory.

### Backward Compatibility
Follow [Proto3 best practices](https://protobuf.dev/programming-guides/proto3/#updating) when modifying messages:
- Never change the field ID of an existing field.
- Never reuse a field ID.
- Adding fields is safe (old binaries will ignore them).
- Deleting fields is safe (new binaries will ignore old data), but reserve the ID.

### Downstream Usage

The generated code is used extensively throughout the system:
- **Hub (`distensor.hub`)**: Implements `MeshService`, `JobService`, etc., to serve requests.
- **Node (`distensor.node`)**: Implements `WorkerService` and `P2PService` to execute tasks and transfer data.
- **Client (`distensor.comm.grpc_client`)**: Wraps the generated stubs to provide a pythonic, resilient client library.
- **Converters (`distensor.comm.converters`)**: Usage of raw proto objects in business logic is discouraged. We use converters to translate between Protobuf messages and internal Domain Classes (Pydantic models or dataclasses) at the boundary.

## Documentation
The `.proto` files themselves are heavily commented and serve as the source of truth for the API specification.
