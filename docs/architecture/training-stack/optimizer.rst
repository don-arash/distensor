Optimizer Architecture
======================

Distributed optimizer and gradient synchronization.

.. seealso::

   Module reference: :doc:`/modules/optim`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph DistOpt["Distributed Optimizer"]
           DO[DistributedOptimizer]
           GS[GradientSynchronizer]
           GC[GradientClipper]
           BO[Base Optimizer]
           AR[AllReduce<br/>DP groups]
           NC[Norm clipping]
           PU[Parameter updates]
           
           DO --> GS
           DO --> GC
           DO --> BO
           GS --> AR
           GC --> NC
           BO --> PU
       end
       
       style DistOpt fill:#e3f2fd

GradientSynchronizer
--------------------

Coordinates gradient averaging across DP replicas:

.. code-block:: python

   from distensor.optim import GradientSynchronizer

   sync = GradientSynchronizer(
       algorithm="ring",
       bucket_size_mb=25.0,
   )

   # Sync all gradients
   stats = sync.sync_gradients(model.parameters(), dp_group)

**Bucketing**:

Gradients are grouped into buckets for efficient AllReduce:

.. mermaid::

   flowchart LR
       subgraph Gradients
           g1["g1: 1MB"]
           g2["g2: 5MB"]
           g3["g3: 10MB"]
           g4["g4: 8MB"]
           g5["g5: 3MB"]
       end
       
       subgraph Bucket1["Bucket 1: 16MB"]
           b1["g1 + g2 + g3"]
       end
       
       subgraph Bucket2["Bucket 2: 11MB"]
           b2["g4 + g5"]
       end
       
       g1 --> b1
       g2 --> b1
       g3 --> b1
       g4 --> b2
       g5 --> b2
       
       b1 --> AR1[AllReduce]
       b2 --> AR2[AllReduce]

Benefits:

- Fewer AllReduce calls
- Better bandwidth utilization
- Amortize latency overhead

Gradient Scaling
----------------

After AllReduce, gradients are scaled by ``1/dp_degree``:

.. mermaid::

   flowchart LR
       subgraph Workers["Local Gradients"]
           W0["Worker 0: 4.0"]
           W1["Worker 1: 6.0"]
           W2["Worker 2: 2.0"]
       end
       
       AR["AllReduce<br/>(SUM): 12.0"]
       SC["Scale: 12.0 / 3 = 4.0<br/>(average)"]
       
       W0 --> AR
       W1 --> AR
       W2 --> AR
       AR --> SC

This ensures correct learning regardless of DP degree.

Gradient Clipping
-----------------

Clip gradients before optimizer step:

.. code-block:: python

   from distensor.optim import clip_grad_norm

   # After sync, before optimizer.step()
   total_norm = clip_grad_norm(model.parameters(), max_norm=1.0)

For distributed training, norms are computed across all workers.

OptimizerStrategy
-----------------

Different strategies for optimizer state distribution:

.. mermaid::

   flowchart TB
       subgraph Classic["Classic DP"]
           C1["Full parameters"]
           C2["Full optimizer state"]
           C3["AllReduce gradients"]
       end
       
       subgraph Z1["ZeRO-1"]
           Z1a["Full parameters"]
           Z1b["Partitioned optimizer (1/N)"]
           Z1c["AllReduce + AllGather"]
       end
       
       subgraph Z2["ZeRO-2"]
           Z2a["Full parameters"]
           Z2b["Partitioned optimizer"]
           Z2c["ReduceScatter gradients"]
       end
       
       subgraph Z3["ZeRO-3"]
           Z3a["Partitioned parameters"]
           Z3b["Partitioned optimizer"]
           Z3c["AllGather per layer"]
       end
       
       Classic --> Z1
       Z1 --> Z2
       Z2 --> Z3
       
       style Classic fill:#ffebee
       style Z1 fill:#fff3e0
       style Z2 fill:#e8f5e9
       style Z3 fill:#e3f2fd

Memory Comparison
-----------------

For a model with:

- Parameters: P bytes
- Optimizer state: 2P bytes (AdamW: momentum + variance)
- Gradients: P bytes

.. list-table::
   :header-rows: 1

   * - Strategy
     - Per-Worker Memory
     - Communication
   * - Classic DP
     - 4P
     - AllReduce(P)
   * - ZeRO-1
     - P + 2P/N + P = 2P + 2P/N
     - AllReduce(P) + AllGather(P)
   * - ZeRO-2
     - P + 2P/N + P/N = P + 3P/N
     - ReduceScatter(P) + AllGather(P)
   * - ZeRO-3
     - P/N + 2P/N + P/N = 4P/N
     - AllGather(P) per layer

Optimizer Step Distribution
---------------------------

Optimizer step is executed on each worker:

.. code-block:: python

   # Driver sends OptimizerStepCommand
   for worker in workers:
       worker.optimizer_step()

   # Each worker applies update locally
   shard.optimizer.step()
   shard.optimizer.zero_grad()

Integration with Training
-------------------------

.. mermaid::

   sequenceDiagram
       participant T as Trainer
       participant W as Workers
       
       Note over W: Backward pass completes
       T->>W: SyncGradients
       Note over W: AllReduce (DP group)
       Note over W: Scale by 1/dp_degree
       T->>W: OptimizerStep
       Note over W: Apply updates + zero_grad

See Also
--------

- :doc:`training-module` - Training loop
- :doc:`/architecture/data-plane/sync-patterns` - AllReduce patterns
- :doc:`/runbooks/training-lifecycle/optimizer-config` - User guide
