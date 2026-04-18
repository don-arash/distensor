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
           subgraph GRPC["gRPC Servers"]
               CS["WorkerService<br/>:50052"]
               P2P["P2PService<br/>:50053"]
           end

           subgraph Shard["ModelShard"]
               MOD["Module<br/>(FX stage)"]
               OPT["Optimizer<br/>(state)"]
               TP["TPSyncExecutor"]
               PP["PPTransferExecutor"]
           end

           subgraph Backend["Compute Backend"]
               CUDA["CUDABackend"]
               MPS["MPSBackend"]
               CPU["CPUBackend"]
           end

           CS --> Shard
           P2P --> BUF["TensorBuffer"]
           BUF --> Shard
           Shard --> Backend
       end

       style GRPC fill:#e3f2fd
       style Shard fill:#fff3e0
       style Backend fill:#e8f5e9

Node
----

``distensor.node.server.Node`` is the top-level worker process.
It is launched by the ``distensor-node`` CLI
(``distensor/node/server.py::main``) or by
``python -m distensor.node`` (``distensor/node/__main__.py``).

.. code-block:: python

   from distensor.node import Node, NodeConfig

   config = NodeConfig(
       hub_endpoint="localhost:50051",
       port=50052,        # WorkerService gRPC port
       p2p_port=50053,    # P2PService gRPC port
       device="auto",     # auto | cuda | mps | mlx | cpu
   )

   node = Node(config)
   node.start()
   node.wait_for_termination()

``NodeConfig`` (see ``distensor/node/config.py``) also carries
``tls_config``, ``p2p_config``, ``api_key``, ``gpu_type``,
``gpu_memory_gb``, ``gpu_memory_fraction``, and
``heartbeat_interval_seconds``.

**Lifecycle** (``Node.start`` / ``Node.stop``):

1. Detect compute backend (``CUDABackend`` / ``MPSBackend`` /
   ``MLXBackend`` / ``CPUBackend``) via
   ``distensor.node.compute.detect_backend``.
2. Start the WorkerService gRPC server on ``port`` and the
   P2PService gRPC server on ``p2p_port``.
3. Run STUN discovery to learn the public P2P endpoint for NAT
   traversal.
4. Connect to the hub with ``ClientManager`` and register via
   ``MeshService.RegisterNode``.
5. Send periodic ``MeshService.HeartbeatNode`` requests with
   ``WorkerMetrics`` (memory / CPU).
6. On shutdown, unregister with ``MeshService.UnregisterNode``,
   close the ``P2PManager``, and stop both gRPC servers.

ModelShard
----------

``distensor.node.shard.ModelShard`` represents a portion of the
model assigned to this worker:

.. code-block:: python

   from distensor.node.config import OptimizerSpec, ShardMetadata
   from distensor.node.shard import ModelShard

   shard = ModelShard(
       metadata=ShardMetadata(
           job_id="job_1",
           stage_id=0,
           dp_rank=0,
           tp_rank=0,
           is_first_stage=True,
           is_last_stage=False,
       ),
       device="cuda:0",
       tp_executor=tp_sync_executor,   # optional
       pp_executor=pp_transfer_exec,   # optional
       optimizer_spec=OptimizerSpec(optimizer_type="adamw", learning_rate=1e-4),
   )

**State**:

- ``module``: PyTorch ``nn.Module`` loaded from an FX-graph
  payload via ``load_from_bytes`` or directly via
  ``load_module``.
- ``optimizer``: Local optimizer created from ``OptimizerSpec``.
- ``_tp_executor``: ``TPSyncExecutor`` bound to FX marker nodes
  at forward time.
- ``_pp_executor``: ``PPTransferExecutor`` for activation /
  gradient transfers with adjacent stages.
- ``_saved_activations`` / ``_saved_outputs``: per-microbatch
  state retained for backward.

Compute Backend
---------------

Device management lives in ``distensor.node.compute``. Each
backend exposes a uniform surface (``device``, ``capabilities``,
``set_memory_fraction``, ``memory_allocated``):

- ``CUDABackend`` — NVIDIA GPUs, supports memory fraction and
  multi-GPU indexing. Also drives AMD ROCm via HIP.
- ``MPSBackend`` — Apple Silicon via PyTorch MPS. Executes stock
  ``nn.Module`` unchanged. No BF16 (PyTorch MPS limitation).
- ``MLXBackend`` — Apple Silicon via MLX (lazy import).
  **Not auto-selected.** Dormant: advertises capabilities
  (``mlx_available=true``, BF16 support) for future scheduling but
  ``execute()`` requires ``__mlx_aware__ = True`` on the module and
  refuses silent fallback to PyTorch. See :doc:`ADR-0008 </architecture/decisions/0008-mlx-deferred-mps-primary>`.
- ``CPUBackend`` — fallback, MKL-accelerated where available.

``Node._detect_backend`` selects the backend based on
``NodeConfig.device`` (``auto`` dispatches to
``detect_backend``). Auto-detection priority is
NVIDIA > AMD (ROCm) > Apple MPS > CPU; MLX is intentionally
skipped. Multiple shards per node share the same backend; there
is no separate ``DeviceManager`` class. The resolved accelerator
name (e.g. ``Apple M4 Pro``, ``NVIDIA A100-SXM4-80GB``) is
advertised to the hub as ``gpu_type`` and surfaced in the provider
TUI.

Forward Pass
------------

Forward is driven by ``WorkerService.ExecuteCommand`` streaming
a ``ForwardMicrobatch``. ``ComputeServiceImpl`` dispatches to
``ModelShard.forward``.

.. mermaid::

   flowchart TB
       A["WorkerService.ExecuteCommand<br/>(ForwardMicrobatch)"]
       B["ModelShard.forward(input, micro_batch_id)"]
       C["wire_tp_executor(module, tp_executor)"]
       D["module(input) — FX stage"]
       E{"TP marker node?"}
       F["TPSyncExecutor.allreduce / allgather"]
       G["Save activations / outputs"]
       H["CommandResult(output_data, loss?)"]

       A --> B
       B --> C
       C --> D
       D --> E
       E -->|Yes| F
       F --> D
       E -->|No| G
       G --> H

Backward Pass
-------------

Backward is driven by a ``BackwardMicrobatch`` (or by loss
computation on the last stage). ``ModelShard.backward``
retrieves saved activations, runs autograd, and emits the
input-side gradient that the scheduler forwards to the previous
stage over P2P.

.. mermaid::

   flowchart TB
       A["WorkerService.ExecuteCommand<br/>(BackwardMicrobatch)"]
       B["ModelShard.backward(upstream_grad, micro_batch_id)"]
       C["Retrieve saved activations / outputs"]
       D["torch.autograd.backward"]
       E{"TP marker in graph?"}
       F["TPSyncExecutor.allreduce (grad)"]
       G["Accumulate .grad on parameters"]
       H["CommandResult(output_data = input_grad)"]

       A --> B
       B --> C
       C --> D
       D --> E
       E -->|Yes| F
       F --> D
       E -->|No| G
       G --> H

TP Sync Integration
-------------------

``TPSyncExecutor`` is constructed by ``Node.configure_tp_sync``
from a ``TPSyncConfig`` carrying peer endpoints. FX stage
compilation inserts ``tp_allreduce`` / ``tp_allgather``
call_function markers; ``wire_tp_executor`` binds those markers
to live executor closures once per micro-batch. TP peers talk
over ``P2PService`` using ``P2PManager`` connections created
via ``P2PConnectionFactory``.

Optimizer Step
--------------

Optimizer updates are triggered by an ``OptimizerStepCommand``
over ``WorkerService.ExecuteCommand``. The command carries
``step``, ``gradient_clip_norm``, and ``zero_grad_after``:

.. mermaid::

   flowchart TB
       A["ExecuteCommand(OptimizerStepCommand)"]
       B["ModelShard.optimizer_step(step, clip, zero_grad)"]
       C["(optional) DP gradient sync via P2P AllReduce"]
       D["optimizer.step()"]
       E["optimizer.zero_grad() if zero_grad_after"]

       A --> B
       B --> C
       C --> D
       D --> E

TensorBuffer
------------

``distensor.node.server.TensorBuffer`` is a thread-safe
rendezvous between ``P2PServiceImpl`` (which receives tensor
bytes off the wire) and the sync executors
(``TPSyncExecutor``, ``PPTransferExecutor``,
``DPSyncExecutor``), which await them via condition variables
keyed by ``sync_id``. It handles activations, gradients, ring
AllReduce chunks, and AllGather chunks indexed by rank.

See Also
--------

- :doc:`services` - gRPC service details
- :doc:`/architecture/data-plane/sync-patterns` - TP/PP sync
- :doc:`/architecture/data-plane/communication` - Transport layer
- :doc:`/architecture/training-stack/training-module` - Driver coordination
