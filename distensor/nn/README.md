# distensor.nn

`distensor.nn` is the user-facing interface for defining how a PyTorch model should be distributed across a cluster. It bridges standard `torch.nn.Module` definitions with disTensor's distributed execution engine.

## 🌟 Core Concepts

The module is built around three primary abstractions that allow you to define **what** to distribute and **how**:

### 1. `DistributedModel`
The central wrapper around your `torch.nn.Module`. It:
- Holds the **Parallelism Strategy** (DP, TP, PP).
- Validates the sharding configuration against the model structure.
- Generates a **Partition Plan** for execution.
- Provides the `forward_backward` interface used by the `Trainer`.

### 2. `StageMapping` (Pipeline Parallelism)
Defines how layers are partitioned into pipeline stages. It uses a flexible string-based syntax to map module names to stage IDs.

### 3. `TensorParallelSpec` (Tensor Parallelism)
Defines how individual tensors are sharded across devices. Required when `tensor_parallel > 1`. It supports row/column sharding and replication.

---

## 🛠️ Usage

### Basic Example (Pipeline Parallelism Only)

```python
import torch.nn as nn
from distensor import ParallelConfig
from distensor.nn import DistributedModel, StageMapping

# 1. Define your standard PyTorch model
model = nn.Sequential(
    nn.Linear(1024, 1024),  # layers.0
    nn.ReLU(),              # layers.1
    nn.Linear(1024, 1024),  # layers.2
)

# 2. Define parallelism configuration
config = ParallelConfig(pipeline_parallel=2)

# 3. Define how to split the model
# "layers.0:2" expands to ["layers.0", "layers.1"]
mapping = StageMapping.from_dict({
    0: ["layers.0:2"],  # Stage 0
    1: ["layers.2"],    # Stage 1
})

# 4. Create the DistributedModel
dist_model = DistributedModel(model, config, mapping)

# 5. (Optional) Analyze resource usage
analysis = dist_model.analyze(input_shape=(32, 1024))
print(f"Stage 0 Est. Memory: {analysis.memory_per_stage[0] / 1e9:.2f} GB")
```

### Advanced Example (3D Parallelism: DP + TP + PP)

```python
from distensor.nn import TensorParallelSpec, Shard, Replicate

# 1. Define Tensor Parallel strategy
# Use glob patterns to match parameter names
tp_spec = TensorParallelSpec({
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # Column Parallel
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Row Parallel
    "norm.weight": Replicate(),                        # Replicate small weights
})

config = ParallelConfig(
    data_parallel=2,
    pipeline_parallel=4,
    tensor_parallel=2
)

dist_model = DistributedModel(
    model,
    config,
    stage_mapping=mapping,
    tensor_parallel_spec=tp_spec
)
```

### Loading Large Models (Meta Device)

For models too large to fit on a single device (even on CPU), create the model on the `meta` device. This instantiates the model structure without allocating weight memory. Weights are loaded lazily on workers during distributed execution.

#### User-Defined Models

```python
from distensor.nn import DistributedModel, WeightsSource, meta

# 1. Define your model class
class MyLargeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50000, 8192)
        self.layers = nn.ModuleList([TransformerBlock() for _ in range(80)])
        self.head = nn.Linear(8192, 50000)
    # ...

# 2. Instantiate on meta device (no memory allocated for weights)
with meta():
    model = MyLargeTransformer()

# 3. Specify where workers should load weights from
weights_source = WeightsSource.from_local("/path/to/my_model_weights/")
# Or from a URL:
# weights_source = WeightsSource.from_url("https://my-bucket.s3.amazonaws.com/weights.bin")

# 4. Create DistributedModel
dist_model = DistributedModel(
    model,
    config,
    stage_mapping=mapping,
    tensor_parallel_spec=tp_spec,
    weights_source=weights_source,
)
```

#### Pretrained HuggingFace Models

For HuggingFace models, use the `from_pretrained` convenience method:

```python
dist_model = DistributedModel.from_pretrained(
    model_id="meta-llama/Llama-2-70b-hf",
    model_class=LlamaForCausalLM,
    parallel_config=config,
    stage_mapping=mapping,
    tensor_parallel_spec=tp_spec,
    token="hf_...",  # For gated models
    device="meta",
)
```

#### `WeightsSource` Options

| Source Type | Factory Method | Use Case |
|-------------|----------------|----------|
| Local | `WeightsSource.from_local(path)` | Weights on shared filesystem (NFS, EFS) |
| URL | `WeightsSource.from_url(url)` | Direct download from HTTP/S3 |
| HuggingFace | `WeightsSource.from_huggingface(model_id, token=...)` | HuggingFace Hub models |

---

## 📐 Design Choices & Production Implications

### 1. Explicit Configuration over Magic
**Design Choice:** We require users to explicitly define `StageMapping` and `TensorParallelSpec`.
**Implication:** This prevents "magical" auto-sharding failures in production. You know exactly where every layer lives and how every tensor is split. It ensures reproducibility and allows for manual tuning of load balancing.

### 2. Dual Execution Mode
**Design Choice:** `DistributedModel` can run in **Local Mode** or **Remote Mode**.
**Implication:**
- **Local Mode**: If no scheduler is provided, it runs standard PyTorch locally. This is critical for debugging model logic without spinning up a cluster.
- **Remote Mode**: When a `PipelineScheduler` is passed (by `Trainer`), execution is dispatched to the distributed mesh.

### 3. Pre-Flight Validation
**Design Choice:** The system strictly validates sharding configs during initialization.
**Implication:** Errors like "Parameter X is not assigned to any stage" or "Dimension mismatch for TP" are caught immediately at startup, not hours into a training job.

### 4. Partition Plans
**Design Choice:** The `DistributedModel` generates a static `PartitionPlan`.
**Implication:** This plan is a serializable artifact that describes the entire distributed topology. It can be inspected, versioned, or used by downstream tools (schedulers, profilers) to optimize execution.

### 5. Meta Device Support for Any Model
**Design Choice:** Both user-defined models and pretrained models can be instantiated on `torch.device("meta")`.
**Implication:** The driver (coordinator) never needs to hold the full model weights in memory. This is essential for 70B+ parameter models. The model structure is inspected for validation, but actual weights are loaded directly on workers from a `WeightsSource`. This keeps the driver lightweight and enables true out-of-core training.

---

## 🔌 Downstream Integration

`distensor.nn` sits at the top of the stack and interacts with:

- **`distensor.training.Trainer`**: The primary consumer. The trainer calls `dist_model.forward_backward()`, which delegates to the scheduler.
- **`distensor.graph`**: Used internally to trace the model and validate that the `StageMapping` is compatible with the computation graph.
- **`distensor.sync`**: The `PipelineScheduler` (in `sync`) uses the `PartitionPlan` to orchestrate micro-batches and p2p communication.
- **`distensor.checkpoint`**: Saves and loads distributed state dicts based on the sharding specifications held in `DistributedModel`.

---

## 📚 Documentation
*Sphinx documentation for the full API reference will be available in a future release.*
