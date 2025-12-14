# Plan 02: Protocol Definitions - Protobuf Messages & gRPC Services

## Overview

Define the communication protocol layer using Protocol Buffers. This establishes the contract between the Python library, workers, and server infrastructure. The protocol must be versioned, extensible, and support all message types described in PRD Section 9.

---

## Objectives

1. Define protobuf message schemas for all communication
2. Design gRPC service definitions
3. Establish protocol versioning strategy
4. Create Python bindings generation pipeline
5. Document wire format and compatibility rules

---

## Deliverables

### D2.1: Protocol Package Structure

```
distensor/
├── proto/
│   ├── __init__.py
│   ├── common.proto         # Shared types
│   ├── mesh.proto           # Mesh discovery
│   ├── config.proto         # Configuration messages
│   ├── training.proto       # Training operations
│   ├── worker.proto         # Worker commands
│   ├── checkpoint.proto     # Checkpoint coordination
│   └── services.proto       # gRPC service definitions
└── comm/
    └── messages.py          # Generated Python bindings + helpers
```

### D2.2: Common Types (`common.proto`)

**Version Header:**
- `protocol_version: uint32` - Major.minor encoded
- Include in all top-level messages

**Shared Types:**
- `Timestamp` - Unix epoch with nanoseconds
- `Duration` - Duration in nanoseconds
- `TensorMetadata` - Shape, dtype, device info
- `WorkerId` - Unique worker identifier (UUID)
- `JobId` - Unique job identifier (UUID)
- `Error` - Structured error with code, message, details

**Design Choice:**
- Use `google.protobuf.Any` sparingly - prefer explicit types
- All IDs as strings (UUID format) for human readability
- Timestamps in UTC, always include timezone info

### D2.3: Mesh Discovery Messages (`mesh.proto`)

**Request/Response Pairs:**

1. `QueryMeshRequest` / `MeshInfo`
   - Filter by requirements (GPU type, memory, region)
   - Response includes worker counts, GPU breakdown, availability

2. `CheckAvailabilityRequest` / `Availability`
   - Input: ParallelConfig
   - Output: feasibility, worker count, estimated start time, issues list

3. `QueryFeasibleConfigsRequest` / `FeasibleConfigsResponse`
   - Input: ModelProfile, Requirements, budget
   - Output: List of FeasibleConfig with throughput/cost estimates

4. `EstimateCostRequest` / `CostEstimate`
   - Input: model profile, parallel config, num_steps
   - Output: total cost, duration, breakdown by resource

**Key Message Structures:**
- `MeshInfo`: total_workers, gpu_breakdown (map), availability_windows
- `FeasibleConfig`: config, estimated_throughput, estimated_cost, confidence
- `ModelProfile`: params_count, memory_requirements, compute_estimates

### D2.4: Configuration Messages (`config.proto`)

**ParallelConfig Message:**
- All 4D parallelism degrees
- AllReduce operation name
- Serialized from Python dataclass

**ShardingConfig Oneof:**
- `auto` - Level 0, empty
- `hints` - Level 1, ShardingHints message
- `stage_mapping` - Level 2, StageMapping message
- `tensor_spec` - Level 3, TensorParallelSpec message

**PartitionPlan Message:**
- Stage definitions with layer assignments
- Tensor sharding specs per layer
- Worker assignments (filled by server)
- Visualization data (optional, for debugging)

### D2.5: Training Messages (`training.proto`)

**Core Training Operations:**

1. `ForwardBackwardRequest` / `LossResult`
   - Request: job_id, step, batch_metadata (not full data - that's streamed)
   - Response: loss, gradient_norm, micro_batch_losses, attribution, timing

2. `Attribution` Message
   - dp_replicas_used: repeated int32
   - workers_by_stage: map<int32, WorkerList>
   - stage_forward_times_ms: map<int32, float>
   - stage_backward_times_ms: map<int32, float>

3. `Timing` Message
   - total_ms, forward_ms, backward_ms, comm_ms
   - Per-stage breakdown

4. `OptimizerStepRequest` / `OptimizerStepResponse`
   - Request: job_id, step
   - Response: success, new_gradient_norm (post-clip)

5. `DiagnosticsRequest` / `Diagnostics`
   - Request: include flags (gradients, activations, etc.)
   - Response: structured diagnostic data

### D2.6: Worker Commands (`worker.proto`)

**Pipeline Commands (oneof):**
- `ForwardMicrobatch`: micro_batch_id, activations (bytes)
- `BackwardMicrobatch`: micro_batch_id, gradients (bytes)
- `SyncGradients`: sync_id, reduction_op

**Worker Registration:**
- `RegisterWorkerRequest`: hardware_profile, network_capabilities
- `RegisterWorkerResponse`: worker_id, assigned_region

**Health & Status:**
- `HeartbeatRequest`: worker_id, status, current_job
- `HeartbeatResponse`: ack, commands (if any)
- `WorkerStatus` enum: IDLE, BUSY, DRAINING, OFFLINE

### D2.7: Checkpoint Messages (`checkpoint.proto`)

**Checkpoint Coordination:**
- `SaveCheckpointRequest`: job_id, step, destination_path
- `SaveCheckpointResponse`: success, shard_locations, manifest
- `LoadCheckpointRequest`: job_id, source_path
- `LoadCheckpointResponse`: success, shard_assignments

**Manifest Structure:**
- `CheckpointManifest`: version, step, model_config, shard_files, optimizer_state_files

### D2.8: gRPC Service Definitions (`services.proto`)

**MeshService:**
- `QueryMesh(QueryMeshRequest) returns (MeshInfo)`
- `CheckAvailability(CheckAvailabilityRequest) returns (Availability)`
- `QueryFeasibleConfigs(QueryFeasibleConfigsRequest) returns (FeasibleConfigsResponse)`
- `EstimateCost(EstimateCostRequest) returns (CostEstimate)`

**JobService:**
- `SubmitJob(SubmitJobRequest) returns (SubmitJobResponse)`
- `GetJobStatus(GetJobStatusRequest) returns (JobStatus)`
- `CancelJob(CancelJobRequest) returns (CancelJobResponse)`

**TrainingService:**
- `ForwardBackward(ForwardBackwardRequest) returns (LossResult)`
- `OptimizerStep(OptimizerStepRequest) returns (OptimizerStepResponse)`
- `GetDiagnostics(DiagnosticsRequest) returns (Diagnostics)`

**CheckpointService:**
- `SaveCheckpoint(SaveCheckpointRequest) returns (SaveCheckpointResponse)`
- `LoadCheckpoint(LoadCheckpointRequest) returns (LoadCheckpointResponse)`

**WorkerService (for workers to implement):**
- `ExecuteCommand(stream PipelineCommand) returns (stream CommandResult)`
- `LoadModelShard(LoadShardRequest) returns (LoadShardResponse)`
- `Heartbeat(HeartbeatRequest) returns (HeartbeatResponse)`

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **4D Parallelism First-Class** | All config messages explicitly include DP/TP/PP/SP |
| **Loss Attribution** | Dedicated Attribution message with full provenance |
| **Mesh-Aware Configuration** | Mesh query messages return feasibility and constraints |

---

## Protocol Versioning Strategy

**Version Format:** `MAJOR.MINOR` encoded as `(major << 16) | minor`

**Compatibility Rules:**
- Minor versions: backward compatible additions only
- Major versions: breaking changes, require client upgrade
- Servers must support N-1 major version during transition

**Version Negotiation:**
- Client sends supported version range in initial handshake
- Server responds with selected version
- Connection fails if no compatible version

---

## Dependencies

- **External:** protobuf, grpcio, grpcio-tools
- **Internal:** Depends on Plan 01 for exception types

---

## Build Pipeline

1. Proto compilation step in build process
2. Generated Python files committed to repo (for non-dev installs)
3. `make proto` target for regeneration
4. CI validates generated files are up-to-date

---

## Testing Strategy

**Note:** Once Plan 03.5 exists, add at least one sandbox-backed contract test that exercises real gRPC request/response flows against Dockerized endpoints (compose by default; swarm optional).

1. **Schema Tests:**
   - All messages serialize/deserialize correctly
   - Unknown fields are preserved (forward compatibility)

2. **Contract Tests:**
   - Request/response pairs are consistent
   - Required fields are enforced

3. **Compatibility Tests:**
   - Old client with new server (within version policy)
   - Message evolution tests

---

## Open Source Considerations

- Proto files are the contract - document extensively
- Separate `distensor-proto` package for other language bindings
- Version changelog for protocol changes
- Examples of custom clients in other languages

---

## Success Criteria

1. All proto files compile without errors
2. Generated Python bindings pass type checking
3. Round-trip serialization tests pass
4. Protocol documentation is complete
5. Version negotiation works correctly

