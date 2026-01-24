Communication Layer
===================

Transport and communication infrastructure.

.. seealso::

   Module reference: :doc:`/modules/comm`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Comm["Communication Layer"]
           CM["ClientManager<br/>(gRPC)"]
           P2P["P2PManager<br/>(direct)"]
           TR["Transport<br/>(abstract)"]
           CP["Connection Pool"]
           
           CM --> CP
           P2P --> CP
           TR --> CP
       end
       
       style Comm fill:#e3f2fd

gRPC Communication
------------------

Control plane communication uses gRPC with protocol buffers.

ClientManager
^^^^^^^^^^^^^

Manages connections to Hub and worker services:

.. code-block:: python

   from distensor.comm import ClientConfig, ClientManager

   manager = ClientManager(
       ClientConfig(endpoint="localhost:50051", insecure=True)
   )

   # Access service stubs
   manager.mesh.get_info(...)
   manager.job.submit(...)
   manager.training.forward(...)
   manager.sync.get_topology(...)

   manager.close()

Services
^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Service
     - Port
     - Purpose
   * - MeshService
     - 50051
     - Worker registration, mesh info
   * - JobService
     - 50051
     - Job submission, status
   * - TrainingService
     - 50060
     - Forward/backward execution
   * - CheckpointService
     - 50060
     - Checkpoint coordination
   * - SyncService
     - 50051
     - Topology distribution

P2P Communication
-----------------

Worker-to-worker communication for sync operations.

P2PManager
^^^^^^^^^^

Manages direct connections between workers:

.. code-block:: python

   from distensor.comm.p2p import P2PManager

   p2p = P2PManager(local_address="0.0.0.0:50053")

   # Connect to peer
   await p2p.connect_to_peer("worker-1", "10.0.0.2:50053")

   # Send tensor
   await p2p.send_tensor("worker-1", tensor, sync_id="tp_sync_layer_0")

   # Receive tensor
   tensor = await p2p.recv_tensor("worker-1", sync_id="tp_sync_layer_0")

Connection Pool
^^^^^^^^^^^^^^^

Connections are lazily created and pooled:

- Automatic reconnection on failure
- Health checks via heartbeat
- Thread-safe access

Transport Modes
---------------

.. list-table::
   :header-rows: 1

   * - Mode
     - Use Case
     - Implementation
   * - InProcess
     - Unit tests
     - Direct function calls
   * - LocalSocket
     - Integration tests
     - Unix domain sockets
   * - gRPC
     - Production
     - gRPC with optional TLS

Security
--------

TLS
^^^

Enable TLS for production:

.. code-block:: python

   from distensor.comm import ClientConfig

   config = ClientConfig(
       endpoint="hub.example.com:50051",
       tls_cert="/path/to/cert.pem",
       tls_key="/path/to/key.pem",
       tls_ca="/path/to/ca.pem",
   )

Authentication
^^^^^^^^^^^^^^

Worker authentication via tokens:

.. code-block:: python

   config = ClientConfig(
       endpoint="hub.example.com:50051",
       auth_token="worker_token_abc123",
   )

Retry Policy
------------

gRPC calls use exponential backoff:

.. code-block:: python

   from distensor.comm import RetryConfig

   retry = RetryConfig(
       max_attempts=3,
       initial_backoff_ms=100,
       max_backoff_ms=5000,
       backoff_multiplier=2.0,
   )

Serialization
-------------

Tensors are serialized for transport:

.. code-block:: python

   from distensor.comm.serialization import tensor_to_bytes, tensor_from_bytes

   # Serialize
   data = tensor_to_bytes(tensor)

   # Deserialize
   tensor = tensor_from_bytes(data, dtype=torch.float32, shape=(1024, 1024))

Compression options:

- None (default for small tensors)
- LZ4 (fast, good for large tensors)
- ZSTD (better ratio, slower)

See Also
--------

- :doc:`sync-patterns` - Sync algorithms
- :doc:`/architecture/control-plane/hub` - Hub services
- :doc:`/modules/proto` - Proto definitions
