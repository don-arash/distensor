Wrapping Your Training Loop
===========================

This guide shows how to integrate disTensor with your existing PyTorch
training code using the real Python API. The ``Trainer`` connects to a
hub via ``hub_endpoint``; topology is fetched from the hub at
``run()`` / ``train_step()`` time, so you do not need to pass worker
endpoints explicitly.

API Reference
-------------

Key public APIs used below (all re-exported from ``distensor``):

- :func:`distensor.init` — initialize a session with mode and credentials
- :func:`distensor.query_mesh` — query available mesh resources
- :func:`distensor.plan_and_allocate` — plan parallelism and allocate workers
- :func:`distensor.request_allocation` — request a raw worker allocation
- :func:`distensor.release_allocation` — release an allocation
- :func:`distensor.analyze_config_feasibility` — check a config against the mesh
- :func:`distensor.estimate_cost` — estimate training cost
- :class:`distensor.ParallelConfig` — parallelism configuration
- :class:`distensor.AllocationConstraints` — allocation requirements
- :class:`distensor.nn.DistributedModel` — distributed model wrapper
- :class:`distensor.optim.DistributedOptimizer` — distributed optimizer
- :class:`distensor.training.Trainer` — training orchestrator

For sharding/pipeline types (:class:`distensor.nn.StageMapping`,
:class:`distensor.nn.ShardingSpec`, :class:`distensor.nn.Shard`,
:class:`distensor.nn.Replicate`) see :doc:`/modules/training` and
:doc:`model-setup`.

Authentication
--------------

disTensor uses API keys for cloud modes (``sandbox`` and ``cloud``).
Keys are resolved in this order:

1. Explicit ``api_key`` argument to :func:`distensor.init`
2. ``DISTENSOR_API_KEY`` environment variable
3. ``~/.distensor/credentials`` file

.. code-block:: bash

   # Option 1: Environment variable (recommended for CI/CD)
   export DISTENSOR_API_KEY="dt_u_your_api_key_here"

   # Option 2: Credentials file (recommended for local dev)
   mkdir -p ~/.distensor
   echo "dt_u_your_api_key_here" > ~/.distensor/credentials
   chmod 600 ~/.distensor/credentials

Execution Modes
---------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Mode
     - Description
     - API Key Required
   * - ``local``
     - Single process, simulated parallelism
     - No
   * - ``local_distributed``
     - Multi-process, real communication
     - No
   * - ``local_workers``
     - Real worker daemons locally
     - No
   * - ``sandbox``
     - Docker/hub sandbox, limited scale
     - Yes
   * - ``cloud``
     - Full cloud infrastructure
     - Yes

The ``Trainer`` resolves its hub via the ``hub_endpoint`` argument.
In sandbox and cloud modes, the hub is also reachable via the
``DISTENSOR_HUB_ENDPOINT`` environment variable used by
:func:`distensor.query_mesh` / :func:`distensor.plan_and_allocate`.

Trainer Constructor
-------------------

The real signature:

.. code-block:: python

   Trainer(
       model,                          # DistributedModel
       optimizer,                      # DistributedOptimizer
       hub_endpoint=None,              # e.g. "localhost:50051"
       job_id=None,                    # optional; auto-generated if None
       topology=None,                  # TopologyAssignment; fetched from hub if None
       node_endpoints=None,            # {node_id: {"compute": "...", "p2p": "..."}}
       callbacks=None,                 # list[TrainingCallback]
       micro_batch_size=8,
       gradient_accumulation_steps=1,
   )

Key points:

- There is **no** ``allocation.topology``, ``allocation.worker_endpoints``,
  ``allocation.hub_endpoint``, or ``allocation.job_id``. A
  :class:`distensor.TrainingAllocation` exposes ``run_id``, ``workers``,
  ``parallel_config``, ``batch_recommendation``, and
  ``memory_per_rank_gb`` only.
- The hub is the source of truth for topology. When you pass a
  ``hub_endpoint``, the trainer assigns and fetches topology for you.
- Pass ``node_endpoints`` only if you are bypassing the hub's node
  registry; normally you do not need to.

Basic Cloud Integration
-----------------------

.. code-block:: python

   import os
   import torch
   import distensor as ds

   from distensor.nn import DistributedModel, StageMapping, ShardingSpec, Shard
   from distensor.optim import DistributedOptimizer
   from distensor.training import Trainer

   # 1. Initialize session (API key from env / credentials file)
   ds.init(mode="cloud")

   # 2. Your PyTorch model and optimizer
   model = YourModel()
   base_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

   # 3. Parallelism config + sharding
   config = ds.ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2)

   stage_mapping = StageMapping.from_dict({
       0: ["embedding", "layers.0", "layers.1"],
       1: ["layers.2", "layers.3", "head"],
   })

   tp_spec = ShardingSpec.from_dict({
       # Column-parallel (shard output dim)
       "layers.*.attn.qkv.weight": Shard(dim=0),
       "layers.*.mlp.fc1.weight": Shard(dim=0),
       # Row-parallel (shard input dim; AllReduce after forward)
       "layers.*.attn.proj.weight": Shard(dim=1),
       "layers.*.mlp.fc2.weight": Shard(dim=1),
   })

   # 4. Wrap model and optimizer
   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )
   dist_optimizer = DistributedOptimizer(base_optimizer, dist_model)

   # 5. Allocate workers against the mesh
   constraints = ds.AllocationConstraints(
       worker_count=config.total_workers,
       compute_backends=["cuda"],
       min_gpu_memory_gb=24.0,
       tp_degree=config.tensor_parallel,
       pp_degree=config.pipeline_parallel,
   )
   allocation = ds.request_allocation(run_id="my-run-001", constraints=constraints)

   # 6. Create the trainer. Topology is fetched from the hub using run_id / job_id.
   hub_endpoint = os.environ.get("DISTENSOR_HUB_ENDPOINT", "api.distensor.dev:443")

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=hub_endpoint,
       job_id=allocation.run_id,
       micro_batch_size=4,
       gradient_accumulation_steps=8,
   )

   # 7. Run training
   try:
       result = trainer.run(loader, epochs=10)
       print(f"Final loss: {result.final_loss:.4f} after {result.total_steps} steps")
   finally:
       ds.release_allocation(run_id=allocation.run_id)

Planner-Driven Workflow
-----------------------

:func:`distensor.plan_and_allocate` derives DP/TP/PP from a
:class:`distensor.ModelSpecs` and allocates matching workers in one
call. The returned :class:`distensor.TrainingAllocation` gives you the
chosen ``parallel_config`` plus a ``batch_recommendation``:

.. code-block:: python

   import distensor as ds

   ds.init(mode="cloud")

   model_specs = ds.ModelSpecs(
       num_params=7_000_000_000,
       dtype="bf16",
       optimizer_strategy="zero3",
   )

   alloc = ds.plan_and_allocate(
       run_id="training-job-123",
       model_specs=model_specs,
       target_global_batch=128,
       compute_backends=["cuda"],
   )

   print(f"DP={alloc.parallel_config.data_parallel} "
         f"TP={alloc.parallel_config.tensor_parallel} "
         f"PP={alloc.parallel_config.pipeline_parallel}")
   print(f"Workers: {len(alloc.workers)}")
   print(f"Micro-batch: {alloc.batch_recommendation.micro_batch_size}")
   print(f"Memory/rank: {alloc.memory_per_rank_gb:.1f} GB")

   # Feed the derived config into your DistributedModel, then into Trainer
   # using `job_id=alloc.run_id` and the hub endpoint, as above.

Step-by-Step Training
---------------------

For fine-grained control use :meth:`~distensor.training.Trainer.train_step`:

.. code-block:: python

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=hub_endpoint,
       job_id=allocation.run_id,
       micro_batch_size=4,
       gradient_accumulation_steps=8,
   )

   for epoch in range(num_epochs):
       for batch in loader:
           step_result = trainer.train_step(batch["input_ids"], batch["labels"])

           if step_result.step % 100 == 0:
               print(
                   f"epoch={epoch} step={step_result.step} "
                   f"loss={step_result.loss:.4f} "
                   f"grad_norm={step_result.grad_norm:.4f} "
                   f"fwd={step_result.forward_ms:.1f}ms "
                   f"bwd={step_result.backward_ms:.1f}ms "
                   f"sync={step_result.sync_ms:.1f}ms"
               )

           if not step_result.is_valid():
               print("NaN/Inf detected, stopping")
               break

Custom Loss Functions
---------------------

``trainer.train_step`` accepts a :class:`distensor.training.LossConfig`.
The built-in ``loss_type`` values are ``"cross_entropy"`` (default),
``"mse"``, ``"bce"``, and ``"nll"``. Custom losses can be registered
with ``register_loss``:

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.nn.functional as F
   from distensor.training import LossConfig, register_loss

   @register_loss("focal")
   class FocalLoss(nn.Module):
       def __init__(self, gamma: float = 2.0, **_kwargs):
           super().__init__()
           self.gamma = gamma

       def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
           ce = F.cross_entropy(output, target, reduction="none")
           pt = torch.exp(-ce)
           return ((1 - pt) ** self.gamma * ce).mean()

   loss_config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
   result = trainer.train_step(batch, labels, loss_config=loss_config)

Training Callbacks
------------------

disTensor ships two built-in callbacks,
:class:`distensor.training.LoggingCallback` and
:class:`distensor.training.EarlyStoppingCallback`. Checkpointing,
TensorBoard, and Weights & Biases integrations are intentionally **not**
built in — write a small :class:`distensor.training.TrainingCallback`
subclass instead. See :doc:`/runbooks/advanced/custom-callbacks` for
ready-to-use templates (including the distributed-checkpoint pattern
that must fire from inside ``trainer.run()``).

.. code-block:: python

   from distensor.training import (
       EarlyStoppingCallback,
       LoggingCallback,
       Trainer,
       TrainingCallback,
   )
   from distensor.training.hooks import TrainingState


   class PeriodicCheckpoint(TrainingCallback):
       def __init__(self, path_template: str, every_n_steps: int) -> None:
           self._template = path_template
           self._every = every_n_steps

       def on_step_end(self, trainer, state: TrainingState, result) -> None:
           if state.step > 0 and state.step % self._every == 0:
               trainer.save_checkpoint(self._template.format(step=state.step))


   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=hub_endpoint,
       job_id=allocation.run_id,
       callbacks=[
           LoggingCallback(log_every_n_steps=10),
           PeriodicCheckpoint("s3://bucket/ckpt/step_{step:06d}", every_n_steps=1000),
           EarlyStoppingCallback(patience=100, min_delta=0.001),
       ],
   )

Resume and Checkpoints
----------------------

``Trainer.run`` accepts ``resume_from``; ``Trainer.save_checkpoint`` and
``Trainer.load_checkpoint`` route through the distributed checkpointer
when workers are live:

.. code-block:: python

   result = trainer.run(loader, epochs=10, resume_from="s3://bucket/ckpt/step_005000")
   manifest = trainer.save_checkpoint("s3://bucket/ckpt/final")

Local Development
-----------------

For quick local testing against a local hub:

.. code-block:: python

   import distensor as ds
   from distensor.training import Trainer

   ds.init(mode="local")  # or "sandbox" against a dockerized hub

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",
       micro_batch_size=8,
   )
   result = trainer.run(loader, epochs=1)

Environment Variables
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``DISTENSOR_API_KEY``
     - API key for cloud authentication
   * - ``DISTENSOR_HUB_ENDPOINT``
     - Hub gRPC endpoint used by mesh discovery
   * - ``DISTENSOR_MODE``
     - Default execution mode

See Also
--------

- :doc:`/modules/training` — Training module reference
- :doc:`/runbooks/getting-started/quickstart` — Quick start guide
- :doc:`/runbooks/job-management/worker-allocation` — Allocation details
- :doc:`/runbooks/advanced/custom-callbacks` — Callback patterns
- :doc:`/architecture/control-plane/cloud` — Cloud control plane
