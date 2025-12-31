# disTensor Architecture

**disTensor** is a decentralized distributed training platform that leverages heterogeneous consumer compute for large-scale machine learning training jobs. It provides explicit control over 4D parallelism (Data, Tensor, Pipeline, Sequence) while keeping your training loop structure intact.

## 🏗️ System Overview

```mermaid
graph TB
    subgraph User["User Process"]
        direction TB
        U[User Code]
        T[Trainer]
        M[DistributedModel]
        O[DistributedOptimizer]
    end

    subgraph Hub["Central Hub"]
        direction TB
        H[Hub Server]
        NR[NodeRegistry]
        JR[JobRegistry]
        TR[TopologyRegistry]
    end

    subgraph Mesh["Compute Mesh"]
        direction TB
        N1[Node 1<br/>ComputeService<br/>P2PService]
        N2[Node 2<br/>ComputeService<br/>P2PService]
        N3[Node N<br/>ComputeService<br/>P2PService]
    end

    U --> T
    T --> M
    T --> O
    T -->|gRPC| H
    H --> NR
    H --> JR
    H --> TR
    H -->|gRPC| N1
    H -->|gRPC| N2
    H -->|gRPC| N3
    N1 <-->|P2P| N2
    N2 <-->|P2P| N3
    N1 <-->|P2P| N3

    style User fill:#e3f2fd
    style Hub fill:#fff3e0
    style Mesh fill:#e8f5e9
```

## 📦 Module Architecture

### Core Infrastructure

```mermaid
graph TD
    subgraph Core["distensor.core"]
        Config[Configuration<br/>ParallelConfig]
        Session[Session Management<br/>init(), reset()]
        Modes[Execution Modes<br/>local/sandbox/production]
        Exceptions[Exception Hierarchy]
    end

    subgraph Comm["distensor.comm"]
        Transport[Transport Layer<br/>gRPC/InProcess/LocalSocket]
        Clients[Service Clients<br/>ClientManager]
        P2P[P2P Networking<br/>NAT Traversal]
        Security[TLS/Auth]
    end

    subgraph Data["distensor.data"]
        Sources[Data Sources<br/>FileSource/SyntheticSource]
        Loader[DataLoader<br/>Global Batching]
        Streaming[Streaming<br/>Serialization/Transport]
    end

    Core --> Comm
    Comm --> Data
```

### Distributed Execution Stack

```mermaid
graph TD
    subgraph User["User Layer"]
        NN[distensor.nn<br/>DistributedModel<br/>StageMapping<br/>TensorParallelSpec]
    end

    subgraph Training["Training Layer"]
        Training[distensor.training<br/>Trainer<br/>PipelineScheduler<br/>ExecutionPlan]
    end

    subgraph Sync["Synchronization Layer"]
        Sync[distensor.sync<br/>TPSyncExecutor<br/>PPSyncExecutor<br/>DPSyncExecutor]
    end

    subgraph Node["Compute Layer"]
        Node[distensor.node<br/>ModelShard<br/>ComputeService<br/>P2PService]
    end

    User --> Training
    Training --> Sync
    Training --> Node
    Sync --> Node
```

### Supporting Systems

```mermaid
graph TD
    subgraph Hub["Control Plane"]
        Hub[distensor.hub<br/>NodeRegistry<br/>JobRegistry<br/>TopologyRegistry]
    end

    subgraph Analysis["Analysis & Optimization"]
        Graph[distensor.graph<br/>Model Analysis<br/>Partition Plans]
        Mesh[distensor.mesh<br/>Feasibility Analysis<br/>Cost Estimation]
        Profiling[distensor.profiling<br/>Performance Profiling]
    end

    subgraph Persistence["Persistence & Results"]
        Checkpoint[distensor.checkpoint<br/>Distributed Checkpoints]
        Results[distensor.results<br/>Metrics & Attribution]
        Optim[distensor.optim<br/>DistributedOptimizer<br/>Gradient Sync]
    end

    Hub --> Training
    Graph --> NN
    Mesh --> Training
    Profiling --> Training
    Checkpoint --> Training
    Results --> Training
    Optim --> Training
```

## 🔄 Execution Flow

```mermaid
sequenceDiagram
    participant U as User
    participant T as Trainer
    participant H as Hub
    participant N as Nodes
    participant S as Sync

    U->>T: trainer.fit(dataloader)
    T->>H: Request topology assignment
    H->>T: Return TopologyAssignment
    T->>N: Load model shards via ShardLoader
    N->>T: Shards loaded

    loop Training Step
        U->>T: Next batch from dataloader
        T->>T: Split batch for DP replicas
        T->>S: Execute pipeline schedule
        S->>N: Forward pass (with TP sync)
        N->>S: Activations
        S->>N: Backward pass (with TP sync)
        N->>S: Gradients
        T->>N: DP gradient sync
        T->>N: Optimizer step
    end

    T->>H: Report progress
    T->>U: Return metrics
```

## 🎯 Key Design Principles

| Principle | Implementation | Benefit |
|-----------|----------------|---------|
| **Explicit 4D Parallelism** | `ParallelConfig(dp=4, tp=2, pp=4, sp=1)` | User controls all distribution axes |
| **Driver-Mediated** | Data loading and orchestration in user process | Standard PyTorch workflow |
| **P2P Synchronization** | Workers sync directly (TP/DP/PP) | Hub not on critical path |
| **Immutable Plans** | `ExecutionPlan` compiled once, executed repeatedly | Predictable, debuggable |
| **Fail-Fast Validation** | Pre-flight checks at startup | Catch errors before training |
| **Testable Architecture** | Multiple execution modes (`local` → `production`) | CI/CD friendly |

## 📊 Communication Patterns

```mermaid
flowchart TD
    subgraph Control["Control Plane (gRPC)"]
        C1[Topology Assignment]
        C2[Model Shard Loading]
        C3[Pipeline Commands]
        C4[Checkpoint Ops]
    end

    subgraph Data["Data Plane (P2P)"]
        D1[TP AllReduce<br/>Ring Algorithm]
        D2[PP Transfers<br/>Point-to-Point]
        D3[DP Gradient Sync<br/>Ring AllReduce]
        D4[Checkpoint Streaming]
    end

    subgraph Timing["Latency Requirements"]
        T1[TP: <1ms<br/>Critical Path]
        T2[PP: 1-10ms<br/>Pipeline Bubble]
        T3[DP: 10-100ms<br/>At Step End]
    end

    Control --> Data
    Data --> Timing
```

## 🏭 Production Deployment

```mermaid
graph TB
    subgraph User["User Environment"]
        CLI[distensor CLI/SDK]
        Scripts[Training Scripts]
    end

    subgraph Control["Control Plane"]
        Hub[Hub Server<br/>+ Redis/Etcd]
        Registry[Node Registry]
        JobQueue[Job Queue]
    end

    subgraph Compute["Compute Mesh"]
        GPU_Nodes[GPU Nodes<br/>A100/H100]
        CPU_Nodes[CPU Nodes<br/>Graviton/AMD]
    end

    subgraph Storage["Storage & Monitoring"]
        S3[S3/Object Store]
        Metrics[Metrics/Logs]
        Tracing[Distributed Tracing]
    end

    CLI --> Control
    Scripts --> Control
    Control --> Compute
    Compute --> Storage
    Control --> Metrics
    Compute --> Tracing
```

## 📚 Module Reference

| Module | Purpose | Key Classes |
|--------|---------|-------------|
| **`distensor.core`** | Foundation | `ParallelConfig`, `JobConfig`, `Session` |
| **`distensor.hub`** | Orchestration | `Hub`, `NodeRegistry`, `TopologyRegistry` |
| **`distensor.node`** | Compute Units | `ModelShard`, `ComputeService`, `P2PService` |
| **`distensor.comm`** | Communication | `ClientManager`, `P2PManager`, `Transport` |
| **`distensor.sync`** | Synchronization | `TPSyncExecutor`, `DPSyncExecutor`, `RingAllReduce` |
| **`distensor.nn`** | Model Distribution | `DistributedModel`, `StageMapping`, `TensorParallelSpec` |
| **`distensor.training`** | Orchestration | `Trainer`, `PipelineScheduler`, `ExecutionPlan` |
| **`distensor.optim`** | Optimization | `DistributedOptimizer`, `GradientSynchronizer` |
| **`distensor.data`** | Data Pipeline | `DataLoader`, `BatchSplitter`, `StreamManager` |
| **`distensor.checkpoint`** | Persistence | `save_checkpoint`, `load_checkpoint` |
| **`distensor.graph`** | Analysis | `GraphAnalyzer`, `PartitionPlan` |
| **`distensor.mesh`** | Resource Mgmt | `analyze_feasibility`, `estimate_cost` |
| **`distensor.profiling`** | Performance | `profile_training`, `ProfileResult` |
| **`distensor.results`** | Metrics | `Attribution`, `LossResult`, `StageTiming` |

## 🚀 Execution Modes

| Mode | Description | Use Case | Network |
|------|-------------|----------|---------|
| **`local`** | Single process, in-memory | Development, unit tests | None |
| **`local_distributed`** | Multi-process, local sockets | Integration testing | Local |
| **`local_workers`** | Real worker daemons | Full stack testing | Local |
| **`sandbox`** | Cloud infra, limited scale | End-to-end testing | Network |
| **`production`** | Full cloud infrastructure | Production training | Network |

## 🔧 Key Technologies

- **gRPC**: Control plane communication with protocol buffers
- **PyTorch**: Model execution and tensor operations
- **P2P Networking**: Direct worker-to-worker tensor transfers
- **Ring AllReduce**: Bandwidth-optimal gradient synchronization
- **Meta Device**: Memory-efficient model loading for large models
- **Stateful Streaming**: Exact resume capability for data pipelines

## 📈 Scaling Characteristics

| Parallelism | Scaling Factor | Communication Pattern | Memory Scaling |
|-------------|----------------|----------------------|----------------|
| **Data Parallel** | Linear (GPUs) | AllReduce at step end | O(1) per replica |
| **Tensor Parallel** | Sub-linear | AllReduce per layer | O(1/tp_degree) |
| **Pipeline Parallel** | Sub-linear | P2P between stages | O(pp_degree) peak |
| **Sequence Parallel** | Linear (tokens) | AllReduce per layer | O(1/sp_degree) |

This architecture enables disTensor to scale from single-GPU development to massive distributed training jobs while maintaining a consistent, user-friendly API.