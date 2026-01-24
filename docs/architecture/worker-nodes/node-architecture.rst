Node Architecture
=================

Worker node design and components.

.. seealso::

   Module reference: :doc:`/modules/node`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Node["Worker Node"]
           subgraph GRPC["gRPC Server"]
               CS["ComputeService<br/>:50060"]
               CKS["CheckpointSvc<br/>:50060"]
               P2P["P2PService<br/>:50053"]
           end
           
           subgraph Shard["ModelShard"]
               MOD["Module<br/>(layers)"]
               OPT["Optimizer<br/>(state)"]
               TP["TPSyncExec<br/>(sync)"]
           end
           
           subgraph Devices["Device Manager"]
               G0["GPU 0"]
               G1["GPU 1"]
               G2["GPU 2"]
               G3["GPU 3"]
           end
           
           CS --> Shard
           CKS --> Shard
           P2P --> Shard
           Shard --> Devices
       end
       
       style GRPC fill:#e3f2fd
       style Shard fill:#fff3e0
       style Devices fill:#e8f5e9

NodeServer
----------

Main entry point for worker nodes:

.. code-block:: python

   from distensor.node import NodeServer, NodeConfig

   config = NodeConfig(
       compute_port=50060,
       p2p_port=50053,
       hub_endpoint="hub:50051",
       gpu_ids=[0, 1],
   )

   server = NodeServer(config)
   server.start()

**Lifecycle**:

1. Register with Hub (provides capabilities)
2. Send periodic heartbeats
3. Accept job assignments
4. Execute training operations
5. Deregister on shutdown

ModelShard
----------

Represents a portion of the model assigned to this worker:

.. code-block:: python

   from distensor.node import ModelShard, ShardMetadata

   shard = ModelShard(
       metadata=ShardMetadata(
           stage_id=0,
           tp_rank=0,
           is_first_stage=True,
           is_last_stage=False,
       ),
       module=nn_module,
       device="cuda:0",
       tp_executor=tp_sync_executor,
   )

**State**:

- ``module``: PyTorch nn.Module for this shard
- ``optimizer``: Local optimizer instance
- ``activations``: Stored activations for backward
- ``gradients``: Accumulated gradients

Forward Pass
------------

.. mermaid::

   flowchart TB
       A["ComputeService.Forward(input, micro_batch_id)"]
       B["ModelShard.forward(input)"]
       C["For each layer"]
       D["layer.forward(x)"]
       E{"TP sync point?"}
       F["TPSyncExecutor.allreduce()"]
       G["Store activations"]
       H["Return output"]
       
       A --> B
       B --> C
       C --> D
       D --> E
       E -->|Yes| F
       F --> C
       E -->|No| C
       C -->|Done| G
       G --> H

Backward Pass
-------------

.. mermaid::

   flowchart TB
       A["ComputeService.Backward(upstream_grad, micro_batch_id)"]
       B["ModelShard.backward(upstream_grad)"]
       C["Retrieve stored activations"]
       D["For each layer (reverse)"]
       E["layer.backward(grad)"]
       F{"TP sync point?"}
       G["TPSyncExecutor.allreduce_grad()"]
       H["Accumulate gradients"]
       I["Return input gradients (for PP)"]
       
       A --> B
       B --> C
       C --> D
       D --> E
       E --> F
       F -->|Yes| G
       G --> D
       F -->|No| D
       D -->|Done| H
       H --> I

TP Sync Integration
-------------------

``TPSyncExecutor`` is invoked at sync points during forward/backward:

.. code-block:: python

   # During forward, after row-parallel layer
   output = layer(input)
   output = tp_executor.allreduce(output, sync_id=f"{layer_name}_fwd")

   # During backward, after column-parallel layer (for input gradient)
   grad_input = tp_executor.allreduce(grad_input, sync_id=f"{layer_name}_bwd")

Optimizer Step
--------------

.. mermaid::

   flowchart TB
       A["ComputeService.OptimizerStep()"]
       B["ModelShard.optimizer_step()"]
       C["optimizer.step()<br/>(apply updates)"]
       D["optimizer.zero_grad()<br/>(clear gradients)"]
       
       A --> B
       B --> C
       C --> D

Device Manager
--------------

Manages GPU resources on the node:

.. code-block:: python

   from distensor.node import DeviceManager

   dm = DeviceManager(gpu_ids=[0, 1, 2, 3])

   # Get device for a shard
   device = dm.allocate_device(shard_id="job_1_stage_0_tp_0")

   # Report memory
   print(dm.get_memory_usage(device))

Multi-GPU nodes can host multiple shards.

See Also
--------

- :doc:`services` - gRPC service details
- :doc:`/architecture/data-plane/sync-patterns` - TP/PP sync
- :doc:`/architecture/training-stack/training-module` - Driver coordination
