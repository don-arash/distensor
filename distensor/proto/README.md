# Protocol Package (`distensor.proto`)

Generated protobuf messages and gRPC service stubs for disTensor.

## Proto Files

| File | Purpose |
|------|---------|
| `common.proto` | Shared types: `VersionHeader`, `Error`, `WorkerId`, `JobId`, `Timestamp` |
| `config.proto` | Configuration: `ParallelConfig`, `ShardingConfig`, `StageMapping` |
| `mesh.proto` | Mesh discovery: `MeshInfo`, `Requirements`, `FeasibleConfig` |
| `training.proto` | Training ops: `LossResult`, `Attribution`, `Diagnostics` |
| `worker.proto` | Worker commands: `PipelineCommand`, `HeartbeatRequest`, `OptimizerConfig`, `OptimizerStepCommand` |
| `checkpoint.proto` | Checkpointing: `SaveCheckpointRequest`, `CheckpointManifest` |
| `services.proto` | gRPC services: `MeshService`, `JobService`, `TrainingService`, `CheckpointService`, `WorkerService` |

### Optimizer Messages (worker.proto)

```protobuf
// Optimizer configuration sent from trainer to nodes
message OptimizerConfig {
  string optimizer_type = 1;       // "adam", "adamw", "sgd"
  float learning_rate = 2;
  float weight_decay = 3;
  float beta1 = 4;                 // For Adam variants
  float beta2 = 5;
  float eps = 6;
  float momentum = 7;              // For SGD
  bool nesterov = 8;
  map<string, float> extra_params = 9;
}

// Command to apply optimizer step on a node
message OptimizerStepCommand {
  JobId job_id = 1;
  int64 step = 2;
  float gradient_clip_norm = 3;
  bool zero_grad_after = 4;
}
```

These messages enable distributed optimization where each node creates a local
optimizer matching the trainer's configuration and applies updates independently.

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

