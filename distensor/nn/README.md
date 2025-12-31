# distensor.nn - Distributed Neural Network Module

The `distensor.nn` module provides the bridge between standard PyTorch models and disTensor's distributed execution engine.

## 🏗️ Core Concept: DistributedModel

`DistributedModel` is a wrapper around a `torch.nn.Module`. It serves two main purposes:

1.  **Definition**: It holds the parallelism strategy (`ParallelConfig`, `StageMapping`, `TensorParallelSpec`) that defines *how* the model should be distributed.
2.  **Execution Interface**: It provides the `forward_backward` method which the `Trainer` calls.
    *   **Local Mode**: If no scheduler is present, it runs locally (great for debugging logic).
    *   **Distributed Mode**: If a `PipelineScheduler` is provided (by `Trainer`), it delegates execution to the distributed mesh.

```python
import distensor as ds
from distensor.nn import DistributedModel, StageMapping

# 1. Your PyTorch Model
model = MyLargeTransformer()

# 2. Define Parallelism
config = ds.ParallelConfig(pipeline_parallel=4, tensor_parallel=2)

# 3. Define Pipeline Stages (Manual sharding for control)
# Maps layer names to stage indices [0, 1, 2, 3]
mapping = StageMapping.from_dict({
    0: ["layers.0:8"],
    1: ["layers.8:16"],
    2: ["layers.16:24"],
    3: ["layers.24:32"],
})

# 4. Wrap it
dist_model = DistributedModel(model, config, mapping)
```

## 🚀 Execution Flow

When `Trainer.train_step()` is called:

1.  It calls `dist_model.forward_backward(batch, labels, scheduler=...)`.
2.  `DistributedModel` checks if a `scheduler` is provided.
3.  **If Remote**: It passes the inputs to `scheduler.execute_forward_backward()`. The scheduler handles the serialization and RPC calls to the workers.
4.  **If Local**: It runs `model(batch)` and `loss.backward()` locally on the driver.

## 🧩 Sharding Components

### 1. StageMapping (Pipeline Parallelism)
Defines the boundaries for Pipeline Parallelism. You typically group layers into contiguous blocks.
*   **Input**: A dict mapping `stage_id` -> list of `layer_names` (or glob patterns).
*   **Validation**: The system checks if all parameters are assigned to exactly one stage.

### 2. TensorParallelSpec (Tensor Parallelism)
Defines how individual tensors are sharded. This is required if `tensor_parallel > 1`.
*   **Shard(dim)**: Splits the tensor along dimension `dim`.
*   **Replicate()**: Duplicates the tensor across all TP ranks (e.g., LayerNorm weights).

```python
from distensor.nn import TensorParallelSpec, Shard, Replicate

tp_spec = TensorParallelSpec({
    "layers.*.self_attn.q_proj.weight": Shard(dim=0),  # Column Parallel
    "layers.*.self_attn.o_proj.weight": Shard(dim=1),  # Row Parallel
    "norm.weight": Replicate(),
})
```

## 🔍 Model Analysis

The module includes tools to estimate memory and compute requirements *before* you run on a cluster.

```python
from distensor.nn import analyze_model

analysis = analyze_model(model, mapping, input_shape=(32, 1024))
print(f"Stage 0 Memory: {analysis.memory_per_stage[0] / 1e9:.2f} GB")
```

## Extending Support

To support custom `torch.nn` modules that `torch.fx` cannot trace automatically, you may need to register them or ensure they are compliant with PyTorch's symbolic tracing requirements. See `distensor/graph/README.md` for details on the tracing mechanism.
