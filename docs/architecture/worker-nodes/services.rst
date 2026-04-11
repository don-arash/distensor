Node Services
=============

gRPC services exposed by worker nodes.

ComputeService
--------------

Primary service for training operations.

**Port**: 50060

**Methods**:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Method
     - Request
     - Description
   * - ``LoadShard``
     - LoadShardRequest
     - Load model shard with TP config
   * - ``UnloadShard``
     - UnloadShardRequest
     - Release shard resources
   * - ``Forward``
     - ForwardRequest
     - Execute forward pass
   * - ``Backward``
     - BackwardRequest
     - Execute backward pass
   * - ``SyncGradients``
     - SyncGradientsRequest
     - Trigger DP AllReduce
   * - ``OptimizerStep``
     - OptimizerStepRequest
     - Apply optimizer update
   * - ``GetShardInfo``
     - GetShardInfoRequest
     - Query shard metadata

LoadShard
^^^^^^^^^

Load a model shard onto the worker:

.. code-block:: protobuf

   message LoadShardRequest {
     string job_id = 1;
     int32 stage_id = 2;
     int32 tp_rank = 3;
     bytes model_state = 4;        // Serialized parameters
     OptimizerSpec optimizer = 5;
     TPSyncConfig tp_config = 6;   // Peer endpoints, sync patterns
     DPSyncConfig dp_config = 7;   // DP group info
   }

Forward
^^^^^^^

Execute forward pass for a micro-batch:

.. code-block:: protobuf

   message ForwardRequest {
     string job_id = 1;
     int32 micro_batch_id = 2;
     bytes input_tensor = 3;
     optional bytes labels = 4;    // Only for last stage
     LossConfig loss_config = 5;
   }

   message ForwardResponse {
     bytes output_tensor = 1;
     optional float loss = 2;      // Only for last stage
     bool success = 3;
     string error_message = 4;
   }

Backward
^^^^^^^^

Execute backward pass:

.. code-block:: protobuf

   message BackwardRequest {
     string job_id = 1;
     int32 micro_batch_id = 2;
     bytes upstream_gradient = 3;  // Empty for last stage
   }

   message BackwardResponse {
     bytes input_gradient = 1;     // For PP transfer to previous stage
     bool success = 2;
   }

CheckpointService
-----------------

Worker-side RPCs that the driver uses to gather per-worker shards
during a distributed checkpoint save/load.

**Port**: 50060 (shared with ComputeService)

**Methods**:

.. list-table::
   :header-rows: 1

   * - Method
     - Description
   * - ``SaveCheckpointShard``
     - Save this worker's model and/or optimizer shard to the
       destination path and return a ``ShardLocation`` with
       ``(stage_id, dp_rank, tp_rank)`` resolved from the shard
       metadata. **This is the only checkpoint RPC the current
       distributed save path invokes** — see
       ``distensor.checkpoint.distributed.DistributedCheckpointer.save_distributed``.
   * - ``LoadCheckpointShard``
     - Restore a single shard from a ``ShardLocation`` into this
       worker's model/optimizer. Called by the coordinator during
       resume-from-checkpoint.
   * - ``PrepareCheckpoint``
     - Reserved. Defined in ``services.proto`` for a future
       two-phase-commit variant of distributed save. Not invoked by
       the current save path.
   * - ``FinalizeCheckpoint``
     - Reserved. Paired with ``PrepareCheckpoint`` for the future
       two-phase-commit variant. Not invoked by the current save path.

.. note::

   The current ``save_distributed`` implementation issues one
   ``SaveCheckpointShard`` per worker sequentially and writes the
   manifest only if every worker succeeded. There is no multi-phase
   commit protocol on the critical path today. See
   :doc:`/architecture/supporting-systems/checkpoint` for the
   full sequence diagram.

P2PService
----------

Direct worker-to-worker communication.

**Port**: 50053

**Methods**:

.. list-table::
   :header-rows: 1

   * - Method
     - Description
   * - ``SendTensor``
     - Send tensor to peer (unary)
   * - ``ReceiveTensor``
     - Receive tensor from peer
   * - ``StreamTensors``
     - Bidirectional streaming for AllReduce
   * - ``Ping``
     - Health check

Tensor Transfer
^^^^^^^^^^^^^^^

.. code-block:: protobuf

   message TensorMessage {
     string sync_id = 1;          // Identifies the sync operation
     int32 chunk_index = 2;       // For ring AllReduce
     bytes data = 3;              // Serialized tensor
     TensorMetadata metadata = 4; // dtype, shape
   }

HealthService
-------------

Standard gRPC health checking.

**Port**: 50060

**Methods**:

- ``Check``: Return health status
- ``Watch``: Stream health updates

Service Registration
--------------------

Services are registered on startup:

.. code-block:: python

   from distensor.node import NodeServer

   server = NodeServer(config)

   # Services auto-registered:
   # - ComputeService on :50060
   # - CheckpointService on :50060
   # - P2PService on :50053
   # - HealthService on :50060

   server.start()

Error Handling
--------------

Services return structured errors:

.. code-block:: protobuf

   message ErrorResponse {
     ErrorCode code = 1;
     string message = 2;
     map<string, string> context = 3;
   }

   enum ErrorCode {
     UNKNOWN = 0;
     SHARD_NOT_FOUND = 1;
     OUT_OF_MEMORY = 2;
     SYNC_TIMEOUT = 3;
     PEER_UNREACHABLE = 4;
   }

See Also
--------

- :doc:`node-architecture` - Worker internals
- :doc:`/modules/proto` - Proto definitions
