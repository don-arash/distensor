# Training Module

The `distensor.training` module implements the high-level orchestration for distributed training. It acts as the "conductor," coordinating data flow, pipeline schedules, and synchronization across the worker mesh.

## 🧠 Architecture

The training loop follows a **Driver-Mediated Pipeline** architecture for inter-stage communication, while leveraging **Peer-to-Peer (P2P)** communication for intra-stage synchronization (Tensor Parallelism).

```mermaid
flowchart TD
    Driver["Trainer / Scheduler"] -->|Forward(Input)| Stage0
    Stage0 -->|Output| Driver
    Driver -->|Forward(Output)| Stage1
    Stage1 -->|Output| Driver
    Driver -->|...| StageN

    subgraph "Worker Node (Stage X)"
        Compute -->|P2P AllReduce| TP_Peer["TP Peer"]
    end
```
/ End of Selection
```

### Key Components

*   **`Trainer`** (`trainer.py`): The main entry point. It manages the training loop, integrates with the Hub, and handles checkpointing.
*   **`PipelineScheduler`** (`scheduler.py`): The execution engine. It implements pipeline schedules (1F1B, GPipe) by orchestrating `Forward` and `Backward` RPC calls to workers. It runs on the driver (user process).
*   **`ShardLoader`** (`shard_loader.py`): Responsible for slicing the user's `DistributedModel` and loading the appropriate parameters onto each worker based on their TP/PP rank.
*   **`OptimizerStep`** (`optimizer_step.py`): Coordinates the distributed optimizer step, triggering P2P Gradient AllReduce across Data Parallel replicas.

## 🔄 Execution Flow

### 1. Initialization & Topology Assignment
When you initialize a `Trainer`, it contacts the Hub to request resources. The Hub returns a `TopologyAssignment` which maps specific worker nodes to (DP, TP, PP) coordinates.

### 2. Model Distribution (`ShardLoader`)
Before training starts, the `ShardLoader`:
1.  Traverses your PyTorch model.
2.  Determines which layer belongs to which Pipeline Stage.
3.  Slices parameters for Tensor Parallelism (if enabled).
4.  Sends the model shards and optimizer configuration to the assigned workers via gRPC.

### 3. The Training Loop (`train_step`)
For each global batch:

1.  **Data Parallel Split**: The `Trainer` splits the batch into `dp_degree` chunks.
2.  **Micro-Batching**: Each DP chunk is further split into `num_micro_batches`.
3.  **Pipeline Execution**: The `PipelineScheduler` (one per DP replica) executes the schedule (e.g., 1F1B):
    *   **Forward**: The scheduler sends input micro-batches to Stage 0. It receives the output, then sends it to Stage 1, and so on.
    *   **Backward**: The scheduler coordinates the backward pass in reverse order.
    *   **TP Sync**: *Crucially*, during execution, workers automatically perform P2P AllReduce operations for Tensor Parallel layers without driver intervention.
4.  **Gradient Accumulation**: Gradients are accumulated on workers across micro-batches.
5.  **Global Synchronization**: Once all micro-batches are processed, the `Trainer` triggers a `SyncGradients` command. Workers perform a P2P Ring AllReduce to average gradients across DP replicas.
6.  **Optimizer Step**: Workers apply the parameter updates locally.

## 📦 Data Streaming

Data loading happens in the user process (the Driver).

*   **Input**: The `Trainer` accepts standard PyTorch tensors or dictionaries (e.g., HuggingFace format).
*   **Serialization**: Inputs are serialized into micro-batches.
*   **Transport**: The `PipelineScheduler` sends these serialized micro-batches to Stage 0 workers as part of the `Forward` command.

This design simplifies data loading (you can use standard `torch.utils.data.DataLoader`) and avoids complex distributed data samplers on the workers.

## 🛠️ Usage

```python
from distensor.training import Trainer

# Initialize
trainer = Trainer(model=dist_model, optimizer=dist_optimizer)

# Train
trainer.fit(train_loader, epochs=3)

# Or manual loop
for batch in train_loader:
    metrics = trainer.train_step(batch, labels)
```

## 🧩 Schedules

The `PipelineScheduler` supports:

*   **`GPipe`**: All micro-batches go Forward, then all go Backward. Simple but high memory usage (activations stored for all MBs).
*   **`1F1B`** (One-Forward-One-Backward): Interleaves forward and backward passes. Reduces peak memory usage significantly by freeing activations earlier.
