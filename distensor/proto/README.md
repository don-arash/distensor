# Protocol Package (`distensor.proto`)

Generated protobuf messages and gRPC service stubs for disTensor.

## Proto Files

| File | Purpose |
|------|---------|
| `common.proto` | Shared types: `VersionHeader`, `Error`, `WorkerId`, `JobId`, `Timestamp` |
| `config.proto` | Configuration: `ParallelConfig`, `ShardingConfig`, `StageMapping` |
| `mesh.proto` | Mesh discovery: `MeshInfo`, `Requirements`, `FeasibleConfig` |
| `training.proto` | Training ops: `LossResult`, `Attribution`, `Diagnostics` |
| `worker.proto` | Worker commands: `PipelineCommand`, `HeartbeatRequest` |
| `checkpoint.proto` | Checkpointing: `SaveCheckpointRequest`, `CheckpointManifest` |
| `services.proto` | gRPC services: `MeshService`, `JobService`, `TrainingService`, `CheckpointService`, `WorkerService` |

## Regenerating

After modifying `.proto` files:

```bash
make proto
```

## Service Stubs

Generated stubs in `services_pb2_grpc.py`:

- `MeshServiceStub` - Mesh discovery and feasibility queries
- `JobServiceStub` - Job submission and management
- `TrainingServiceStub` - Forward/backward, optimizer steps
- `CheckpointServiceStub` - Save/load checkpoints
- `WorkerServiceStub` - Worker-side command execution

