Wrapping Your Training Loop
===========================

This guide shows how to integrate disTensor with your existing PyTorch training code,
using proper cloud authentication and the Python API.

API Reference
-------------

Key functions and classes used in this guide:

- :func:`distensor.init` - Initialize session with mode and credentials
- :func:`distensor.request_allocation` - Request worker allocation
- :func:`distensor.release_allocation` - Release allocated workers
- :func:`distensor.query_mesh` - Query available mesh resources
- :func:`distensor.analyze_config_feasibility` - Check config feasibility
- :func:`distensor.estimate_cost` - Estimate training costs
- :class:`distensor.ParallelConfig` - Parallelism configuration
- :class:`distensor.AllocationConstraints` - Allocation requirements
- :class:`distensor.StageMapping` - Pipeline stage mapping
- :class:`distensor.TensorParallelSpec` - Tensor parallel sharding spec
- :class:`distensor.nn.DistributedModel` - Distributed model wrapper
- :class:`distensor.optim.DistributedOptimizer` - Distributed optimizer
- :class:`distensor.training.Trainer` - Training orchestrator

Authentication
--------------

disTensor uses API keys for cloud modes (``sandbox`` and ``production``).
Keys are loaded in this priority order:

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

Choose the mode that matches your development stage:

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
     - Cloud infrastructure, limited scale
     - Yes
   * - ``production``
     - Full cloud infrastructure
     - Yes

Basic Cloud Integration
-----------------------

.. code-block:: python

   import distensor as ds
   import torch

   from distensor.nn import DistributedModel
   from distensor.optim import DistributedOptimizer
   from distensor.training import Trainer

   # 1. Initialize with cloud mode and authentication
   #    API key is loaded from env or credentials file if not provided
   ds.init(mode="production")

   # 2. Define your model (standard PyTorch)
   model = YourModel()

   # 3. Configure parallelism
   config = ds.ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   # 4. Define how to split the model across pipeline stages
   stage_mapping = ds.StageMapping({
       "embedding": 0,
       "layers.0": 0,
       "layers.1": 0,
       "layers.2": 1,
       "layers.3": 1,
       "head": 1,
   })

   # 5. Define tensor parallel sharding spec
   tp_spec = ds.TensorParallelSpec(
       column_parallel=["layers.*.mlp.fc1", "layers.*.attn.qkv"],
       row_parallel=["layers.*.mlp.fc2", "layers.*.attn.proj"],
   )

   # 6. Wrap model and optimizer
   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

   dist_optimizer = DistributedOptimizer(
       base_optimizer=torch.optim.AdamW(dist_model.parameters(), lr=1e-4),
       model=dist_model,
   )

   # 7. Request worker allocation from the cloud
   allocation = ds.request_allocation(
       constraints=ds.AllocationConstraints(
           worker_count=config.total_workers,
           min_gpu_memory_gb=24,
           max_cost_per_hour=10.0,
       ),
   )

   # 8. Create trainer with allocation
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
   )

   # 9. Run training
   try:
       result = trainer.run(data_loader, epochs=10)
       print(f"Training complete! Final loss: {result.final_loss:.4f}")
   finally:
       # Always release allocation when done
       ds.release_allocation(allocation.allocation_id)

Full Cloud Workflow
-------------------

For production workloads, use :func:`distensor.query_mesh`,
:func:`distensor.analyze_config_feasibility`, and :func:`distensor.estimate_cost`:

.. code-block:: python

   import distensor as ds
   from distensor.hub.planner import ModelSpecs

   # Initialize with production mode
   ds.init(mode="production")

   # Query available mesh resources
   mesh = ds.query_mesh()
   print(f"Available workers: {mesh.available_workers}")
   print(f"Total GPU memory: {mesh.total_gpu_memory_gb:.1f} GB")

   # Check if your configuration is feasible
   config = ds.ParallelConfig(
       data_parallel=4,
       tensor_parallel=2,
       pipeline_parallel=2,
   )
   
   feasibility = ds.analyze_config_feasibility(
       model_specs=ModelSpecs(
           num_params=7_000_000_000,  # 7B parameters
           hidden_size=4096,
           num_layers=32,
           vocab_size=32000,
       ),
       parallel_config=config,
   )

   if not feasibility.is_feasible:
       print(f"Configuration not feasible: {feasibility.reason}")
       # Get suggested alternatives
       for alt in feasibility.alternatives:
           print(f"  Alternative: {alt}")

   # Estimate cost before allocating
   cost = ds.estimate_cost(
       parallel_config=config,
       estimated_hours=2.0,
   )
   print(f"Estimated cost: ${cost.total:.2f}")

   # Request allocation with constraints
   allocation = ds.request_allocation(
       constraints=ds.AllocationConstraints(
           worker_count=config.total_workers,
           min_gpu_memory_gb=40,
           preferred_gpu_types=["A100", "H100"],
           max_cost_per_hour=20.0,
           region="us-west",
       ),
   )

   print(f"Allocated {len(allocation.workers)} workers")
   print(f"Hub endpoint: {allocation.hub_endpoint}")
   print(f"Job ID: {allocation.job_id}")

Step-by-Step Training
---------------------

For fine-grained control, use :meth:`distensor.training.Trainer.train_step`:

.. code-block:: python

   import distensor as ds
   from distensor.training import Trainer

   ds.init(mode="production")

   # ... model and allocation setup ...

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
       micro_batch_size=4,
       gradient_accumulation_steps=8,
   )

   try:
       for epoch in range(num_epochs):
           for batch in data_loader:
               step_result = trainer.train_step(
                   batch["input_ids"],
                   batch["labels"],
               )

               if step_result.step % 100 == 0:
                   print(
                       f"Epoch {epoch} Step {step_result.step}: "
                       f"loss={step_result.loss:.4f}, "
                       f"grad_norm={step_result.grad_norm:.4f}"
                   )

               # Check for NaN/Inf
               if not step_result.is_valid():
                   print("Invalid loss detected, stopping training")
                   break
   finally:
       ds.release_allocation(allocation.allocation_id)

Custom Loss Functions
---------------------

Use :func:`distensor.training.register_loss` for custom losses:

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.nn.functional as F

   from distensor.training import LossConfig, register_loss

   @register_loss("focal")
   class FocalLoss(nn.Module):
       def __init__(self, gamma: float = 2.0, **kwargs):
           super().__init__()
           self.gamma = gamma

       def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
           ce = F.cross_entropy(output, target, reduction="none")
           pt = torch.exp(-ce)
           return ((1 - pt) ** self.gamma * ce).mean()

   # Use in training
   loss_config = LossConfig(loss_type="focal", custom_params={"gamma": 2.5})
   result = trainer.train_step(batch, labels, loss_config=loss_config)

Training Callbacks
------------------

Add callbacks for logging, checkpointing, and early stopping. The
built-in callbacks are ``LoggingCallback`` and ``EarlyStoppingCallback``
— distributed checkpointing is done via a user-supplied callback
because the save must fire *inside* ``trainer.run()`` (while the
worker connections are still live) to reach the distributed path.
See :ref:`distributed-checkpoint-callback` for the ready-to-use
template.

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


   callbacks = [
       LoggingCallback(log_every_n_steps=10),
       PeriodicCheckpoint(
           path_template="s3://my-bucket/checkpoints/step_{step:06d}",
           every_n_steps=1000,
       ),
       EarlyStoppingCallback(patience=100, min_delta=0.001),
   ]

   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint=allocation.hub_endpoint,
       job_id=allocation.job_id,
       topology=allocation.topology,
       node_endpoints=allocation.worker_endpoints,
       callbacks=callbacks,
   )

Local Development
-----------------

For local testing without cloud resources:

.. code-block:: python

   import distensor as ds

   # No API key needed for local modes
   ds.init(mode="local")

   # Same model and config setup...

   # For local mode, use localhost hub
   trainer = Trainer(
       model=dist_model,
       optimizer=dist_optimizer,
       hub_endpoint="localhost:50051",  # Local hub
   )

   result = trainer.run(data_loader, epochs=1)

Environment Variables Reference
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``DISTENSOR_API_KEY``
     - API key for cloud authentication
   * - ``DISTENSOR_HUB_ENDPOINT``
     - Default hub endpoint (e.g., ``hub.distensor.dev:50051``)
   * - ``DISTENSOR_MODE``
     - Default execution mode

See Also
--------

- :doc:`/modules/training` - Training module reference
- :doc:`/runbooks/getting-started/quickstart` - Quick start guide
- :doc:`/runbooks/job-management/worker-allocation` - Worker allocation details
- :doc:`/architecture/control-plane/cloud` - Cloud control plane architecture
