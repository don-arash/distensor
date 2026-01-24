Data Loading Architecture
=========================

Distributed data pipeline.

.. seealso::

   Module reference: :doc:`/modules/data`

Overview
--------

.. mermaid::

   flowchart LR
       subgraph Pipeline["Data Loading Pipeline"]
           DS["DataSource<br/>(Files, S3/GCS, Stream)"]
           DL["DataLoader<br/>(Batching, Shuffle, Prefetch)"]
           BS["BatchSplitter<br/>(DP Split, Micro-batching)"]
           DP["DP Replicas"]
           
           DS --> DL
           DL --> BS
           BS --> DP
       end
       
       style Pipeline fill:#e3f2fd

DataSource
----------

Abstract data source interface:

.. code-block:: python

   class DataSource(ABC):
       def __iter__(self) -> Iterator[dict]: ...
       def __len__(self) -> int: ...
       def get_state(self) -> dict: ...
       def set_state(self, state: dict) -> None: ...

Implementations:

- ``FileSource``: Read from files (local, S3, GCS)
- ``SyntheticSource``: Generate synthetic data
- ``StreamingSource``: Stream from remote endpoint

DataLoader
----------

Main data loading interface:

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       micro_batch_size=32,
       shuffle=True,
       seed=42,
       num_workers=4,
       prefetch_batches=4,
   )

**Batch Flow**:

.. mermaid::

   flowchart TB
       S["Source (samples)"]
       C["Collation"]
       B["Batch: 256 samples"]
       
       subgraph DPSplit["DP Split"]
           D0["128 samples"]
           D1["128 samples"]
       end
       
       subgraph Micro0["Micro-batches (DP 0)"]
           M00["32"]
           M01["32"]
           M02["32"]
           M03["32"]
       end
       
       subgraph Micro1["Micro-batches (DP 1)"]
           M10["32"]
           M11["32"]
           M12["32"]
           M13["32"]
       end
       
       S --> C
       C --> B
       B --> D0
       B --> D1
       D0 --> M00
       D0 --> M01
       D0 --> M02
       D0 --> M03
       D1 --> M10
       D1 --> M11
       D1 --> M12
       D1 --> M13

Stateful Resume
---------------

Data loader state is serializable for exact resume:

.. code-block:: python

   # Get current state
   state = loader.get_state()
   # Returns: {"source_position": 1000, "shuffle_seed": 42, ...}

   # Restore state
   loader.set_state(state)

Integrated with checkpointing:

.. code-block:: python

   save_checkpoint(model, optimizer, path, data_loader=loader)
   load_checkpoint(model, optimizer, path, data_loader=loader)

Streaming Mode
--------------

For large datasets, stream without loading all data:

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       streaming=True,
   )

**Benefits**:

- Constant memory usage
- No upfront data loading
- Works with infinite streams

Prefetching
-----------

Hide data loading latency:

.. mermaid::

   gantt
       title Training with Prefetching
       dateFormat X
       axisFormat %s
       
       section Step N
       Forward: 0, 2
       Backward: 2, 4
       Sync: 4, 5
       Optimizer: 5, 6
       
       section Prefetch
       Load N+1: 4, 5
       Load N+2: 5, 6

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       prefetch_batches=4,
       num_workers=4,
   )

See Also
--------

- :doc:`/runbooks/training-lifecycle/data-loading` - User guide
- :doc:`checkpoint` - Saving data state
