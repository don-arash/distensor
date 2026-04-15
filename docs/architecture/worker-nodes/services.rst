Node Services
=============

gRPC services exposed by worker nodes. Worker nodes expose two
gRPC servers: a control-plane server on the compute port
(``50052`` by default) and a P2P data-plane server on ``50053``.
All RPC schemas live in ``distensor/proto/*.proto``.

.. list-table:: Port map
   :header-rows: 1

   * - Component
     - Default port
     - Notes
   * - Hub (control plane)
     - ``50051``
     - ``MeshService``, ``JobService``, ``TrainingService``,
       ``SyncService``, ``CheckpointService``
   * - Node (control plane)
     - ``50052``
     - ``WorkerService`` — configurable via ``NodeConfig.port``
   * - Node (P2P data plane)
     - ``50053``
     - ``P2PService`` — configurable via ``NodeConfig.p2p_port``

WorkerService
-------------

Primary control-plane service implemented by each node. The
Python implementation is
``distensor.node.services.compute.ComputeServiceImpl``, which
subclasses the generated ``WorkerServiceServicer``. Defined in
``distensor/proto/services.proto`` and
``distensor/proto/worker.proto``.

**Port**: 50052

**Methods**:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Method
     - Request / Response
     - Description
   * - ``ExecuteCommand``
     - ``stream PipelineCommand`` / ``stream CommandResult``
     - Bidirectional stream of pipeline commands
       (``ForwardMicrobatch``, ``BackwardMicrobatch``,
       ``SyncGradients``, ``OptimizerStepCommand``,
       ``LoadActivations``, ``SaveActivations``).
   * - ``LoadModelShard``
     - ``LoadShardRequest`` / ``LoadShardResponse``
     - Load a model shard onto the worker with TP/DP/PP sync
       configs and optimizer spec.
   * - ``Heartbeat``
     - ``HeartbeatRequest`` / ``HeartbeatResponse``
     - Unary health/metrics probe.
   * - ``StreamHeartbeat``
     - ``stream HeartbeatRequest`` / ``stream HeartbeatResponse``
     - Long-lived streaming heartbeat.
   * - ``SaveCheckpointShard``
     - ``SaveCheckpointShardRequest`` / ``SaveCheckpointShardResponse``
     - Write this worker's shard to the destination path and
       return a ``ShardLocation``.
   * - ``LoadCheckpointShard``
     - ``LoadCheckpointShardRequest`` / ``LoadCheckpointShardResponse``
     - Restore a shard from a ``ShardLocation``.
   * - ``PrepareCheckpoint``
     - ``CheckpointPrepareRequest`` / ``CheckpointPrepareResponse``
     - Reserved two-phase-commit hook; not invoked by the
       current save path.
   * - ``FinalizeCheckpoint``
     - ``CheckpointFinalizeRequest`` / ``CheckpointFinalizeResponse``
     - Reserved two-phase-commit hook.
   * - ``GetSyncEvents``
     - ``GetSyncEventsRequest`` / ``GetSyncEventsResponse``
     - Return recorded sync events for observability.
   * - ``MeasureP2PLinks``
     - ``MeasureP2PLinksRequest`` / ``MeasureP2PLinksResponse``
     - Probe latency/bandwidth to specified peers.

ExecuteCommand
^^^^^^^^^^^^^^

Pipeline execution is driven by a single bidirectional stream.
The coordinator pushes ``PipelineCommand`` messages and the
worker returns ``CommandResult`` replies. ``PipelineCommand``
carries one of the following in its ``oneof``:

.. code-block:: protobuf

   message PipelineCommand {
     VersionHeader version = 1;
     oneof command {
       ForwardMicrobatch forward = 2;
       BackwardMicrobatch backward = 3;
       SyncGradients sync = 4;
       LoadActivations load = 5;
       SaveActivations save = 6;
       OptimizerStepCommand optimizer_step = 7;
     }
   }

LoadModelShard
^^^^^^^^^^^^^^

``LoadShardRequest`` carries the shard payload plus the
topology context needed to configure local sync executors:

.. code-block:: protobuf

   message LoadShardRequest {
     VersionHeader version = 1;
     JobId job_id = 2;
     int32 stage_id = 3;
     string model_path = 4;
     repeated string layer_names = 5;
     string dtype = 6;
     bytes model_state = 7;             // Serialized FX stage
     bool is_first_stage = 8;
     bool is_last_stage = 9;
     OptimizerConfig optimizer_config = 10;
     int32 dp_rank = 11;
     int32 dp_degree = 12;
     int32 tp_rank = 13;
     int32 tp_degree = 14;
     TPSyncConfig tp_sync_config = 15;
     DPSyncConfig dp_sync_config = 16;
     PPSyncConfig pp_sync_config = 17;
   }

CheckpointService (hub-side)
----------------------------

``CheckpointService`` is a **hub** service, not a node service.
It is implemented by
``distensor.hub.services.checkpoint.CheckpointServiceImpl`` and
exposes ``SaveCheckpoint``, ``LoadCheckpoint``,
``ListCheckpoints``, and ``DeleteCheckpoint`` on port ``50051``.
The hub orchestrates distributed checkpoints by fanning out
``SaveCheckpointShard`` / ``LoadCheckpointShard`` calls to each
worker via ``WorkerService``. See
:doc:`/architecture/supporting-systems/checkpoint` for the full
sequence.

P2PService
----------

Direct worker-to-worker data plane. Implemented by
``distensor.node.services.p2p.P2PServiceImpl`` and defined in
``distensor/proto/services.proto``.

**Port**: 50053

**Methods**:

.. list-table::
   :header-rows: 1

   * - Method
     - Request / Response
     - Description
   * - ``TransferTensor``
     - ``P2PTensorTransfer`` / ``P2PAck``
     - Unary tensor delivery (PP activations/gradients, TP
       chunks).
   * - ``AllReduceStream``
     - ``stream P2PTensorTransfer`` / ``stream P2PTensorTransfer``
     - Bidirectional stream used by ring AllReduce.
   * - ``Probe``
     - ``ProbeRequest`` / ``ProbeResponse``
     - Latency / bandwidth probe.

Service Registration
--------------------

Services are wired up in ``distensor.node.server.Node``:

.. code-block:: python

   from distensor.node import Node, NodeConfig

   node = Node(NodeConfig(
       hub_endpoint="localhost:50051",
       port=50052,       # WorkerService
       p2p_port=50053,   # P2PService
   ))
   node.start()
   node.wait_for_termination()

Internally ``Node._create_server`` calls
``add_WorkerServiceServicer_to_server`` on the compute port,
and ``Node._create_p2p_server`` calls
``add_P2PServiceServicer_to_server`` on the P2P port. No
standalone gRPC health service is registered today; health is
reported via ``Heartbeat`` / ``StreamHeartbeat`` on
``WorkerService`` and via ``MeshService.HeartbeatNode`` to the
hub.

Error Handling
--------------

Responses use the shared ``Error`` message from
``common.proto``:

.. code-block:: protobuf

   message Error {
     ErrorCode code = 1;
     string message = 2;
     map<string, string> details = 3;
   }

``ErrorCode`` values include ``ERROR_CODE_SHARD_NOT_FOUND``,
``ERROR_CODE_OUT_OF_MEMORY``, ``ERROR_CODE_SYNC_TIMEOUT``, and
``ERROR_CODE_PEER_UNREACHABLE`` (see ``common.proto`` for the
full enum).

See Also
--------

- :doc:`node-architecture` - Worker internals
- :doc:`/architecture/data-plane/communication` - Transport layer
- :doc:`/modules/proto` - Proto definitions
