Execution Modes
===============

disTensor supports multiple execution modes for development, testing, and production.

Mode Overview
-------------

.. list-table::
   :header-rows: 1

   * - Mode
     - Description
     - Use Case
     - Network
   * - ``local``
     - Single process, in-memory
     - Development, unit tests
     - None
   * - ``local_distributed``
     - Multi-process, local sockets
     - Integration testing
     - Local
   * - ``local_workers``
     - Real worker daemons
     - Full stack testing
     - Local
   * - ``sandbox``
     - Cloud infra, limited scale
     - End-to-end testing
     - Network
   * - ``production``
     - Full cloud infrastructure
     - Production training
     - Network

Local Mode
----------

Single-process execution for rapid development:

.. code-block:: python

   import distensor

   distensor.init(mode="local")

   # All operations happen in-memory
   # No network, no workers
   trainer = Trainer(model=dist_model, optimizer=dist_optimizer)
   result = trainer.run(loader, epochs=1)

**Characteristics**:

- No network communication
- Sync operations use local tensors
- Fast iteration for development
- Limited to single GPU

Local Distributed Mode
----------------------

Multi-process with local socket communication:

.. code-block:: python

   distensor.init(mode="local_distributed", num_workers=4)

**Characteristics**:

- Spawns worker processes locally
- Uses Unix domain sockets for IPC
- Tests real communication patterns
- Good for integration tests

Local Workers Mode
------------------

Real worker daemons on localhost:

.. code-block:: bash

   # Terminal 1: Start Hub
   python -m distensor.hub --port 50051

   # Terminal 2-5: Start workers
   python -m distensor.node --port 50060 --hub localhost:50051
   python -m distensor.node --port 50061 --hub localhost:50051
   # ...

.. code-block:: python

   distensor.init(
       mode="local_workers",
       hub_endpoint="localhost:50051",
   )

**Characteristics**:

- Full gRPC communication
- Real worker registration
- Tests production code paths
- Uses localhost network

Sandbox Mode
------------

Cloud infrastructure at limited scale:

.. code-block:: bash

   # Start sandbox
   make sandbox-cloud-up
   make sandbox-cloud-migrate

.. code-block:: python

   distensor.init(
       mode="sandbox",
       hub_endpoint="localhost:50051",
       api_endpoint="http://localhost:8000",
       api_key="dst_dev_key",
   )

**Characteristics**:

- Full Hub + Cloud + Workers
- Docker Compose deployment
- End-to-end testing
- Network communication

Production Mode
---------------

Full cloud infrastructure:

.. code-block:: python

   import os

   distensor.init(
       mode="production",
       hub_endpoint=os.environ["DISTENSOR_HUB_ENDPOINT"],
       api_endpoint=os.environ["DISTENSOR_API_ENDPOINT"],
       api_key=os.environ["DISTENSOR_API_KEY"],
   )

**Characteristics**:

- Production Hub + Cloud deployment
- TLS encryption
- Full authentication
- Millions of workers supported

Mode Selection
--------------

The mode is auto-detected based on configuration:

.. code-block:: python

   # Auto-detect based on environment
   distensor.init()

   # Explicit mode
   distensor.init(mode="sandbox")

   # Override via environment variable
   # DISTENSOR_MODE=production

Testing with Modes
------------------

Write tests that work across modes:

.. code-block:: python

   import pytest
   import distensor

   @pytest.fixture
   def trainer():
       distensor.init(mode="local")
       model = create_model()
       dist_model = DistributedModel(model, config)
       dist_optimizer = DistributedOptimizer(optimizer, dist_model)
       return Trainer(model=dist_model, optimizer=dist_optimizer)

   def test_training_step(trainer):
       result = trainer.train_step(batch, labels)
       assert result.loss > 0

For integration tests:

.. code-block:: python

   @pytest.mark.integration
   def test_distributed_training():
       distensor.init(mode="local_distributed", num_workers=4)
       # Test with real communication

See Also
--------

- :doc:`overview` - System architecture
- :doc:`/runbooks/getting-started/environment` - Environment setup
