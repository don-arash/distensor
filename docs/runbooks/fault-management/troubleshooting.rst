Troubleshooting
===============

Common issues and debugging strategies.

Connection Issues
-----------------

"Cannot connect to Hub"
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   Error: Failed to connect to hub at localhost:50051

**Solutions:**

1. Verify Hub is running: ``make sandbox-up`` or check deployment
2. Check endpoint: ``echo $DISTENSOR_HUB_ENDPOINT``
3. Check firewall/network: ``nc -zv localhost 50051``
4. Check TLS: Ensure cert paths are correct if using TLS

"Worker registration failed"
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   Error: Worker registration rejected: version mismatch

**Solutions:**

1. Ensure worker and Hub versions match
2. Check worker credentials
3. Verify worker endpoint is reachable from Hub

Training Failures
-----------------

"Topology mismatch"
^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   Error: Topology mismatch: expected 8 workers, got 6

**Solutions:**

1. Check allocation count matches ``dp × tp × pp``
2. Verify all workers are healthy
3. Request new allocations if workers failed

"Shape mismatch in TP sync"
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   Error: AllReduce shape mismatch: [1024, 512] vs [1024, 256]

**Solutions:**

1. Verify TensorParallelSpec matches model architecture
2. Ensure all TP workers have same input/output shapes
3. Check that row-parallel layers have matching shard dimensions

"Loss NaN/Inf"
^^^^^^^^^^^^^^

.. code-block:: text

   Warning: Loss is NaN at step 1500

**Solutions:**

1. Lower learning rate
2. Enable gradient clipping: ``grad_clip_norm=1.0``
3. Check data for invalid values
4. Reduce batch size

"Out of memory"
^^^^^^^^^^^^^^^

**Solutions:**

1. Reduce micro-batch size
2. Enable gradient checkpointing
3. Increase tensor parallelism
4. Use ZeRO-2 or ZeRO-3

Performance Issues
------------------

Slow TP AllReduce
^^^^^^^^^^^^^^^^^

TP sync should be <1ms for small tensors.

**Diagnosis:**

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(trainer, loader, num_steps=100)
   print(f"communication_overhead: {result.communication_overhead:.2%}")
   print(f"bottleneck: {result.bottleneck} - {result.bottleneck_details}")

**Solutions:**

1. Use NVLink for intra-node TP
2. Reduce TP degree if cross-node
3. Check network bandwidth

Pipeline Bubble
^^^^^^^^^^^^^^^

High idle time in pipeline stages.

**Diagnosis:**

.. code-block:: python

   print(f"pipeline_bubble: {result.pipeline_bubble:.2%}")
   print(f"stage_utilization: {result.stage_utilization}")

**Solutions:**

1. Increase micro-batch count: ``num_micro_batches >= 4 × pp_degree``
2. Use 1F1B schedule instead of GPipe
3. Balance stage sizes (similar FLOPs per stage)

Slow DP Gradient Sync
^^^^^^^^^^^^^^^^^^^^^

**Solutions:**

1. Enable gradient bucketing: ``bucket_size_mb=25``
2. Use ZeRO-2 for large models
3. Check network bandwidth

Debugging Tools
---------------

Inspect Topology
^^^^^^^^^^^^^^^^

.. code-block:: python

   # Query current topology
   from distensor.comm import ClientConfig, ClientManager
   from distensor.proto import GetTopologyRequest, JobId

   manager = ClientManager(
       ClientConfig(endpoint="localhost:50051", insecure=True)
   )
   response = manager.sync.get_topology(
       GetTopologyRequest(job_id=JobId(uuid=run_id))
   )
   for worker in response.workers:
       print(f"{worker.worker_id}: dp={worker.dp_rank}, tp={worker.tp_rank}, pp={worker.pp_stage}")
   manager.close()

Check Worker Health
^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # Via Cloud API (substitute your cloud API base URL)
   CLOUD=https://<your-cloud-api>
   curl -sS "$CLOUD/workers" \
     -H "X-API-Key: $DISTENSOR_API_KEY"

Enable Debug Logging
^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import logging
   logging.getLogger("distensor").setLevel(logging.DEBUG)

Profile Training
^^^^^^^^^^^^^^^^

.. code-block:: python

   from distensor.profiling import profile_training

   result = profile_training(trainer, loader, num_steps=100)
   print(result.summary())

Error Reference
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Error
     - Cause
   * - ``ConfigurationError``
     - Invalid ParallelConfig, topology mismatch
   * - ``CommunicationError``
     - Network failure, worker unreachable
   * - ``CollectiveError``
     - AllReduce failure, rank mismatch
   * - ``CheckpointError``
     - Save/load failure, storage access denied, or per-worker shard
       write failed inside ``DistributedCheckpointer.save_distributed``
   * - ``TrainingError``
     - Training-step-level failure (worker crash, timeout, loss NaN).
       The offending worker's id is included in ``details`` when known.

See Also
--------

- :doc:`recovery` - Automatic and manual recovery
- :doc:`debugging-misconfiguration` - Config-time errors from
  ``DistributedModel`` / ``ParallelConfig`` (error → fix table)
- :doc:`/runbooks/advanced/profiling` - Performance profiling
- :doc:`/runbooks/job-management/monitoring` - Metrics and monitoring
