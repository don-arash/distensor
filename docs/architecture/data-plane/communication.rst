Communication Layer
===================

Transport and communication infrastructure.

.. seealso::

   Module reference: :doc:`/modules/comm`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Comm["distensor.comm"]
           CM["ClientManager<br/>(gRPC service stubs)"]
           P2P["P2PManager<br/>(socket + NAT traversal)"]
           TR["Transport<br/>(gRPC / InProcess / LocalSocket)"]
           SEC["Credentials / TLSConfig"]
           RT["RetryConfig"]

           CM --> SEC
           CM --> RT
           P2P --> SEC
       end

       style Comm fill:#e3f2fd

gRPC Communication
------------------

Control-plane traffic uses gRPC with protocol buffers defined
in ``distensor/proto/*.proto``.

ClientManager
^^^^^^^^^^^^^

``distensor.comm.grpc_client.ClientManager`` lazily creates a
gRPC channel and exposes typed service clients as properties.
Hub-bound channels should be built with
``client_config_for_hub`` so they pick up TLS configuration from
the environment uniformly across the trainer-side surface
(``Trainer``, ``ds.query_mesh``, allocation, sandbox orchestrator):

.. code-block:: python

   from distensor.comm import ClientConfig, ClientManager, client_config_for_hub

   # Hub channel — honors DISTENSOR_HUB_TLS / DISTENSOR_HUB_TLS_CA
   # so the same code talks to an in-network sandbox hub *and* a
   # TLS-fronted production hub without changes.
   hub = ClientManager(client_config_for_hub("localhost:50051"))

   hub.mesh.query_mesh(request)        # MeshClient
   hub.job.submit_job(request)         # JobClient
   hub.training.forward_backward(req)  # TrainingClient
   hub.sync.get_topology(request)      # SyncClient
   hub.checkpoint.save_checkpoint(req) # CheckpointClient (hub-side)

   hub.close()

   # Worker-direct channel — workers don't terminate TLS today, so
   # building ClientConfig by hand with insecure=True is correct
   # here. Do **not** copy this pattern for hub channels.
   worker = ClientManager(
       config=ClientConfig(endpoint="worker-a:50052", insecure=True),
   )

   worker.worker.load_model_shard(req) # WorkerClient (node-side)
   worker.p2p.transfer_tensor(req)     # P2PClient (node-side)

   worker.close()

Authentication is passed through ``Credentials`` (loaded from
the ``api_key`` argument, the ``DISTENSOR_API_KEY`` environment
variable, or ``~/.distensor/credentials``). TLS is passed via
``ClientConfig.tls_config`` — for hub channels,
``client_config_for_hub`` builds the ``TLSConfig`` for you from
the ``DISTENSOR_HUB_TLS`` / ``DISTENSOR_HUB_TLS_CA`` env vars.

Service / Port Map
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Service
     - Host
     - Default port
     - Purpose
   * - ``MeshService``
     - Hub
     - ``50051``
     - Node registration, heartbeat, allocation, topology probes
   * - ``JobService``
     - Hub
     - ``50051``
     - Job submission, status, cancellation, listing
   * - ``TrainingService``
     - Hub
     - ``50051``
     - ``ForwardBackward``, ``OptimizerStep``, metric streams
   * - ``SyncService``
     - Hub
     - ``50051``
     - ``GetTopology``, ``AssignTopology``, sync-event queries
   * - ``CheckpointService``
     - Hub
     - ``50051``
     - Save / load / list / delete checkpoints
   * - ``WorkerService``
     - Node
     - ``50052``
     - ``ExecuteCommand``, ``LoadModelShard``, ``Heartbeat``,
       ``Save/LoadCheckpointShard``, ``GetSyncEvents``,
       ``MeasureP2PLinks``
   * - ``P2PService``
     - Node
     - ``50053``
     - ``TransferTensor``, ``AllReduceStream``, ``Probe``

Hub ports are fixed by ``distensor/hub/server.py``; node ports
are configured via ``NodeConfig.port`` and ``NodeConfig.p2p_port``.

P2P Communication
-----------------

Direct worker-to-worker transport. There are two paths:

1. ``P2PService`` (gRPC on port ``50053``) — used by the
   scheduler and the ``P2PClient`` surface in ``ClientManager``.
2. ``distensor.comm.p2p.P2PManager`` — a low-level socket-based
   manager that handles NAT traversal (direct TCP, UDP hole
   punching via STUN, TURN relay) for peer connections created
   by ``P2PConnectionFactory``.

P2PManager
^^^^^^^^^^

.. code-block:: python

   from distensor.comm import P2PConfig, P2PManager

   p2p = P2PManager(P2PConfig(
       stun_servers=("stun.l.google.com:19302",),
       connect_timeout_seconds=10.0,
       hole_punch_attempts=5,
   ))

   conn = p2p.connect_to_peer("worker-1", "10.0.0.2:50053")
   conn.send(message)                  # length-prefixed proto
   reply = conn.receive(ReplyMessage)

   p2p.close_peer("worker-1")
   p2p.close_all()

``P2PManager`` does not bind a listening socket on construction
— the node's listening side is the ``P2PService`` gRPC server
started by ``Node``. The manager only manages outbound peer
connections and hole-punched UDP sockets.

``STUN`` discovery runs once at node startup
(``discover_public_address``) to populate the public endpoint
advertised to the hub during registration.

Transport Abstraction
---------------------

``distensor.comm.transport`` provides a ``Transport`` /
``Connection`` abstraction used primarily for tests and
simulation. Concrete implementations:

.. list-table::
   :header-rows: 1

   * - Class
     - Use case
     - Notes
   * - ``GrpcTransport`` / ``GrpcConnection``
     - Production
     - Wraps gRPC channels
   * - ``InProcessTransport`` / ``InProcessConnection``
     - Unit tests
     - Direct in-process dispatch
   * - ``LocalSocketTransport`` / ``LocalSocketConnection``
     - ``local_distributed`` mode
     - Length-prefixed messages over Unix / TCP sockets

Security
--------

TLS
^^^

``TLSConfig`` carries PEM paths (not inline bytes):

.. code-block:: python

   from pathlib import Path
   from distensor.comm import ClientConfig, TLSConfig

   tls = TLSConfig(
       root_certs_path=Path("/path/to/ca.pem"),
       certificate_chain_path=Path("/path/to/cert.pem"),
       private_key_path=Path("/path/to/key.pem"),
       verify=True,
   )

   config = ClientConfig(endpoint="hub.example.com:50051", tls_config=tls)

Authentication
^^^^^^^^^^^^^^

API keys are injected as gRPC metadata by ``ClientManager``
after being loaded through ``Credentials``:

.. code-block:: python

   from distensor.comm import ClientConfig, ClientManager, Credentials

   manager = ClientManager(
       config=ClientConfig(endpoint="hub.example.com:50051"),
       credentials=Credentials(api_key="dt_u_..."),
   )

Keys may also be supplied via the ``DISTENSOR_API_KEY``
environment variable or ``~/.distensor/credentials``; use
``distensor.comm.load_credentials`` to resolve the priority
chain.

Retry Policy
------------

``RetryConfig`` governs ``retry_call`` used throughout
``ClientManager``:

.. code-block:: python

   from distensor.comm import RetryConfig

   retry = RetryConfig(
       max_retries=3,
       base_delay_seconds=0.5,
       max_delay_seconds=30.0,
       exponential_base=2.0,
       jitter=True,
   )

Only a fixed set of status codes retry (``UNAVAILABLE``,
``RESOURCE_EXHAUSTED``, ``DEADLINE_EXCEEDED``). Codes such as
``INVALID_ARGUMENT``, ``NOT_FOUND``, ``PERMISSION_DENIED``,
``FAILED_PRECONDITION``, and ``UNAUTHENTICATED`` fail fast.

Serialization
-------------

Tensors travelling over ``WorkerService`` /  ``P2PService`` are
serialized with helpers in ``distensor.node.shard``:

.. code-block:: python

   from distensor.node.shard import serialize_tensor, deserialize_tensor

   data = serialize_tensor(tensor)
   restored = deserialize_tensor(data, device="cuda:0")

These use ``torch.save`` / ``torch.load`` under the hood. Proto
messages carry the bytes plus a ``TensorMetadata`` (dtype,
shape) sibling field; converters in
``distensor.comm.converters`` translate between proto and
Python types for higher-level structures.

See Also
--------

- :doc:`sync-patterns` - Sync algorithms
- :doc:`/architecture/control-plane/hub` - Hub services
- :doc:`/architecture/worker-nodes/services` - Node services
- :doc:`/modules/proto` - Proto definitions
