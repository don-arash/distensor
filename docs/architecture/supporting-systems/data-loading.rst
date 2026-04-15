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
           DS["DataSource<br/>(FileSource, SyntheticSource)"]
           DL["DataLoader<br/>(Prefetch, Shuffle, State)"]
           BS["BatchSplitter<br/>(DP split, Micro-batches)"]
           SM["StreamManager<br/>(gRPC to Stage 0)"]
           DP["Stage 0 Workers"]

           DS --> DL
           DL --> BS
           BS --> SM
           SM --> DP
       end

       style Pipeline fill:#e3f2fd

DataSource
----------

Abstract data source interface (``distensor.data.sources``):

.. code-block:: python

   class DataSource(ABC):
       def __iter__(self) -> DataSourceIterator: ...
       def __len__(self) -> int: ...
       def state_dict(self) -> dict[str, Any]: ...
       def load_state_dict(self, state: dict[str, Any]) -> None: ...

Implementations shipped in ``distensor.data``:

- ``FileSource``: Read local files (``.pt``, ``.pth``, ``.safetensors``, ``.npy``, ``.jsonl``)
- ``SyntheticSource``: Deterministic token-like samples for tests

DataLoader
----------

Main data loading interface (``distensor.data.loader.DataLoader``):

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       micro_batch_size=32,
       dp_degree=4,
       prefetch_batches=4,
       num_workers=2,
       shuffle=True,
       seed=42,
       drop_last=True,
       pin_memory=False,
       stream_manager=None,  # Optional StreamManager for gRPC streaming to Stage 0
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

   # Get current state (epoch, batch_index, source state, RNG)
   state = loader.state_dict()

   # Restore state
   loader.load_state_dict(state)

Integrated with checkpointing via ``distensor.checkpoint``:

.. code-block:: python

   from distensor.checkpoint import load_checkpoint, save_checkpoint

   save_checkpoint(model, optimizer, path, data_loader=loader)
   load_checkpoint(model, optimizer, path, data_loader=loader)

Streaming to Workers
--------------------

The optional ``stream_manager`` argument attaches a ``StreamManager`` that
serializes each global batch and streams it to Stage 0 workers over gRPC
(see ``distensor.data.streaming``). There is no ``streaming=True`` flag;
large datasets are handled by keeping ``FileSource`` lazy and relying on
``PrefetchQueue`` to overlap I/O with training.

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
