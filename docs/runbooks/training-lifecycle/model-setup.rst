Model Setup
===========

Configure your PyTorch model for distributed training with disTensor.

.. seealso::

   Module reference: :doc:`/modules/nn`

Creating a DistributedModel
---------------------------

Wrap your PyTorch model with ``DistributedModel``:

.. code-block:: python

   import distensor as ds
   from distensor.nn import DistributedModel

   # Your standard PyTorch model
   model = YourModel()

   # Configure parallelism
   config = ds.ParallelConfig(
       data_parallel=2,
       tensor_parallel=2,
       pipeline_parallel=2,
   )

   # Wrap for distributed training
   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

Stage Mapping
-------------

Define which layers belong to which pipeline stage:

.. code-block:: python

   # Map layer prefixes to stage indices
   stage_mapping = {
       "embedding": 0,
       "layers.0": 0,
       "layers.1": 0,
       "layers.2": 1,
       "layers.3": 1,
       "head": 1,
   }

For transformer models, a common pattern is to split layers evenly:

.. code-block:: python

   num_layers = 12
   num_stages = 2
   layers_per_stage = num_layers // num_stages

   stage_mapping = {"embedding": 0}
   for i in range(num_layers):
       stage_mapping[f"layers.{i}"] = i // layers_per_stage
   stage_mapping["head"] = num_stages - 1

Tensor Parallel Specification
-----------------------------

Define how to shard layers for tensor parallelism:

.. code-block:: python

   from distensor import TensorParallelSpec

   tp_spec = TensorParallelSpec(
       # Column-parallel: shard output dimension
       column_parallel=[
           "layers.*.mlp.fc1",
           "layers.*.attn.qkv",
       ],
       # Row-parallel: shard input dimension (needs AllReduce)
       row_parallel=[
           "layers.*.mlp.fc2",
           "layers.*.attn.proj",
       ],
   )

**Column-parallel layers** (dim=0):

- Output tensor is sharded across TP workers
- No communication needed after forward

**Row-parallel layers** (dim=1):

- Input tensor is sharded across TP workers
- Requires AllReduce after forward to combine partial outputs

Model Requirements
------------------

For models to work with disTensor:

1. **Standard PyTorch**: Any ``nn.Module`` subclass
2. **Named layers**: Layers must be accessible via ``model.named_modules()``
3. **Clean forward**: Forward should take tensors, return tensors
4. **No in-place ops**: Avoid in-place operations that break autograd

Large Model Loading
-------------------

For models too large to fit in memory during setup, use meta device:

.. code-block:: python

   import torch

   # Load on meta device (no memory allocation)
   with torch.device("meta"):
       model = YourLargeModel()

   # disTensor materializes only the needed shards on each worker
   dist_model = DistributedModel(
       model=model,
       parallel_config=config,
       stage_mapping=stage_mapping,
       tensor_parallel_spec=tp_spec,
   )

See Also
--------

- :doc:`training-loop` - Using the Trainer
- :doc:`optimizer-config` - Optimizer setup
- :doc:`/architecture/training-stack/model-distribution` - Sharding internals
