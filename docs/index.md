---
sd_hide_title: true
---

# disTensor

::::{grid} 1
:class-container: sd-text-center sd-p-4

:::{grid-item}
:class: sd-fs-1 sd-fw-bold
disTensor
:::

:::{grid-item}
:class: sd-fs-4
Decentralized distributed training with explicit 4D parallelism control.
:::

:::{grid-item}

```{button-ref} install
:color: primary
:class: sd-px-4 sd-mx-1

Install
```

```{button-ref} tour
:color: secondary
:outline:
:class: sd-px-4 sd-mx-1

Take the tour
```

```{button-ref} playground
:color: secondary
:outline:
:class: sd-px-4 sd-mx-1

Open the playground
```

:::

::::

---

You bring a PyTorch model and say how it should be split across data,
tensor, and pipeline dimensions. disTensor plans the topology, allocates
workers across the mesh, wires the communication, and runs your training
loop — without hiding the distribution behind magic.

(install)=
## Install

**Trainer SDK** — submit and monitor distributed training jobs:

```bash
pip install distensor
```

**Compute provider** — contribute a Mac to the mesh:

```bash
DISTENSOR_API_KEY=dt_p_... curl -fsSL https://<your-api-server>/install/macos.sh | bash
```

**Development** — editable install from source:

```bash
make dev
```

*→ Full guide: {doc}`runbooks/getting-started/quickstart`.*

## Execution modes

`ds.init(mode=...)` picks how your session talks to workers. Every mode
below uses the **same** user-facing API — the tour on this page works
unchanged across all of them — so you can iterate in `local` and move to
`cloud` without rewriting code.

*→ Deep dive: {doc}`architecture/system-design/execution-modes`.*

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} `local`
:class-header: sd-font-weight-bold

Single process, simulated mesh.

^^^
Fake 8×80 GB workers. No hub, no network. Use for API exploration,
unit tests, and this tour. `trainer.fit()` is a no-op here.
:::

:::{grid-item-card} `local_distributed`
:class-header: sd-font-weight-bold

Multi-process, real backend.

^^^
Multiple processes on one machine with real gRPC and collectives.
The right mode for integration tests of your sharding spec.
:::

:::{grid-item-card} `local_workers`
:class-header: sd-font-weight-bold

Real worker daemons, locally.

^^^
Spawns actual `distensor-node` daemons on localhost. End-to-end
runs without a hub cluster.
:::

:::{grid-item-card} `sandbox`
:class-header: sd-font-weight-bold

Shared dev cluster.

^^^
Connects to the shared sandbox hub. Requires an API key. Limited
scale, free, good for getting-started walkthroughs against real
hardware.
:::

:::{grid-item-card} `cloud`
:class-header: sd-font-weight-bold

Full cloud mesh.

^^^
Production hub, metered, full scale. Requires an API key with a
paid account. This is what you ship to.
:::

:::{grid-item-card} Picking a mode
:class-header: sd-font-weight-bold

Start in `local`, graduate.

^^^
Develop your sharding in `local`, validate end-to-end in
`local_workers`, smoke-test in `sandbox`, then flip to
`cloud`. Same code, different backend.
:::

::::

(tour)=
## A six-step tour

Every snippet below runs against `mode="local"` — no hub, no GPUs, no
account. The goal is to show the shape of the API. Step 6 is where you
graduate to a real mode.

### 1. Initialize a session

```python
import distensor as ds

ds.reset()
ds.init(mode="local")
```

`reset()` clears any previous session (the session object is a global
singleton — re-init requires a reset first). `init("local")` sets up the
simulated backend: no gRPC, no worker processes, just an in-memory mesh
the rest of the API can plan against.

*→ Full guide: {doc}`runbooks/getting-started/environment`.*

### 2. Query the mesh

```python
mesh = ds.query_mesh()

print(f"Available workers: {mesh.available_workers}")
for node in mesh.nodes:
    print(f"  {node.node_id}: {node.gpu_type} @ {node.gpu_memory_gb} GB")
```

In `local` mode this returns a fabricated mesh of 8 CUDA workers, each
with 80 GB. In `sandbox`/`cloud` it hits the real hub and returns
whatever's actually online. Same call, same return type.

*→ Deep dive: {doc}`architecture/supporting-systems/mesh-profiling`.*

### 3. Define your PyTorch model

disTensor does not require a special model class. You write a normal
`nn.Module`. The only new thing is the `meta()` context manager, which
skips materializing tensors so you can instantiate very large models
without holding the full weights in memory:

```python
import torch.nn as nn
from distensor.nn import meta

class Block(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.attn_q = nn.Linear(hidden, hidden)
        self.attn_k = nn.Linear(hidden, hidden)
        self.attn_v = nn.Linear(hidden, hidden)
        self.attn_o = nn.Linear(hidden, hidden, bias=False)
        self.mlp_up = nn.Linear(hidden, 4 * hidden)
        self.mlp_down = nn.Linear(4 * hidden, hidden)

class ToyTransformer(nn.Module):
    def __init__(self, num_layers: int, hidden: int, vocab: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([Block(hidden) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

with meta():
    model = ToyTransformer(num_layers=8, hidden=4096, vocab=32_000)
```

:::{dropdown} Want the full, runnable transformer block?
:icon: code

The {doc}`playground notebook <playground>` walks through the same flow
end-to-end — install, init, mesh, sharding, planner, and reading a run's
training history from the cloud API. Copy cells out of it as a starting
point.
:::

*→ Full guide: {doc}`runbooks/training-lifecycle/model-setup`.*

### 4. Declare how to shard it

Sharding is explicit — disTensor does not try to auto-partition your
model. You say which modules go on which pipeline stage, and which
tensors are sharded along which dimension.

```python
from distensor import ParallelConfig
from distensor.nn import DistributedModel, Shard, ShardingSpec, StageMapping

config = ParallelConfig(
    data_parallel=2,
    tensor_parallel=2,
    pipeline_parallel=2,
)

# Pipeline stages — each entry is a stage, listing the modules it owns.
stage_mapping = StageMapping.from_dict({
    0: ["embed", "layers.0", "layers.1", "layers.2", "layers.3"],
    1: ["layers.4", "layers.5", "layers.6", "layers.7", "lm_head"],
})

# Megatron-style tensor parallelism:
#   Q/K/V are column-parallel (shard the output dim, dim=0)
#   O is row-parallel (shard the input dim, dim=1)
tensor_spec = ShardingSpec.from_dict({
    "layers.*.attn_q.weight": Shard(dim=0),
    "layers.*.attn_q.bias":   Shard(dim=0),
    "layers.*.attn_k.weight": Shard(dim=0),
    "layers.*.attn_k.bias":   Shard(dim=0),
    "layers.*.attn_v.weight": Shard(dim=0),
    "layers.*.attn_v.bias":   Shard(dim=0),
    "layers.*.attn_o.weight": Shard(dim=1),
})

dist_model = DistributedModel(model, config, stage_mapping, tensor_spec)
```

`DistributedModel` validates everything at construction time:
`ParallelConfig.total_workers` has to match the mesh, every module has
to be covered by exactly one stage, shard dims have to divide evenly
by `tensor_parallel`, and so on. You find out about misconfigurations
before training starts, not 20 minutes in.

*→ Deep dive: {doc}`architecture/training-stack/model-distribution`.*

*→ Full guide: {doc}`runbooks/training-lifecycle/sharding-strategies`
for the Megatron-style patterns and a complete 12-layer example.*

### 5. Plan and allocate

If you don't want to pick DP/TP/PP yourself, hand disTensor a
`ModelSpecs` and let the planner derive a config, estimate memory, and
allocate workers in one call:

```python
model_specs = ds.ModelSpecs(
    num_params=1_000_000_000,   # 1B params
    dtype="bf16",
    optimizer_strategy="zero3",
    hidden_size=4096,
    num_layers=32,
    sequence_length=2048,
)

alloc = ds.plan_and_allocate(
    run_id="tour-run",
    model_specs=model_specs,
    target_global_batch=128,
)

print(f"DP={alloc.parallel_config.data_parallel}, "
      f"TP={alloc.parallel_config.tensor_parallel}, "
      f"PP={alloc.parallel_config.pipeline_parallel}")
print(f"Memory per rank: {alloc.memory_per_rank_gb:.2f} GB")
print(f"Micro-batch: {alloc.batch_recommendation.micro_batch_size}, "
      f"grad-accum: {alloc.batch_recommendation.grad_accum_steps}")
print(f"Allocated {len(alloc.workers)} workers")
```

Call `ds.release_allocation(alloc.run_id)` when you're done — in
`sandbox` and `cloud` this releases the lease so other jobs can
use the workers.

*→ Full guide: {doc}`runbooks/job-management/worker-allocation`.*

### 6. Run it

Training only actually executes on modes that have real workers behind
them — `local_workers`, `sandbox`, or `cloud`. Flip the mode, keep
everything above the same, and hand the `DistributedModel` to a
`Trainer`:

```python
import torch
from distensor.training import Trainer
from distensor.optim import DistributedOptimizer

ds.reset()
ds.init(mode="local_workers")   # or "sandbox" / "cloud"

base_optimizer = torch.optim.Adam(dist_model.parameters(), lr=1e-4)
optimizer = DistributedOptimizer(
    base_optimizer=base_optimizer,
    model=dist_model,
    grad_clip=1.0,
)

trainer = Trainer(
    model=dist_model,
    optimizer=optimizer,
    hub_endpoint="localhost:50051",
    micro_batch_size=8,
    gradient_accumulation_steps=4,
)

result = trainer.run(data_loader, epochs=1)
print(f"Final loss: {result.final_loss:.4f}")
```

That's the whole thing. One `mode` string separates "sketching on my
laptop" from "running on 128 H100s"; everything between `init()` and
`trainer.run()` is the same code.

*→ Full guide: {doc}`runbooks/training-lifecycle/training-loop`.*

## Where to go next

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Runbooks
:link: runbooks/index
:link-type: doc

Trainer-facing guides: training loop, checkpointing, data loading,
monitoring, fault recovery. Start here if you're writing a training job.
:::

:::{grid-item-card} Architecture
:link: architecture/index
:link-type: doc

How the system is put together: control plane, data plane, sync,
training stack, worker nodes. Start here if you're contributing to
disTensor itself.
:::

:::{grid-item-card} Module reference
:link: modules/index
:link-type: doc

Auto-generated API reference for every public module — `nn`, `sync`,
`training`, `optim`, `cloud`, `hub`, and the rest.
:::

::::

```{toctree}
:hidden:
:caption: Playground

playground
```

```{toctree}
:hidden:
:caption: Runbooks (Trainer Guide)

runbooks/index
```

```{toctree}
:hidden:
:caption: Architecture (Contributor Guide)

architecture/index
```

```{toctree}
:hidden:
:caption: Module Reference

modules/index
```
