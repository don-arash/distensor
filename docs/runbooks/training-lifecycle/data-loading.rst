Data Loading
============

Configure data pipelines for distributed training.

.. seealso::

   Module reference: :doc:`/modules/data`

DataLoader Overview
-------------------

disTensor's ``DataLoader`` handles global batching and DP-aware splitting:

.. code-block:: python

   from distensor.data import DataLoader, FileSource

   # Define data source
   source = FileSource(
       paths=["data/train/*.jsonl"],
       shuffle=True,
       seed=42,
   )

   # Create loader with global batch size
   loader = DataLoader(
       source=source,
       global_batch_size=256,      # Total batch across all DP replicas
       micro_batch_size=32,        # Per-worker micro-batch
       num_workers=4,
   )

Batch Splitting
---------------

The global batch is automatically split across DP replicas:

.. code-block:: text

   Global Batch (256 samples)
        ├── DP Replica 0: 128 samples
        │       ├── Micro-batch 0: 32 samples
        │       ├── Micro-batch 1: 32 samples
        │       ├── Micro-batch 2: 32 samples
        │       └── Micro-batch 3: 32 samples
        └── DP Replica 1: 128 samples
                ├── Micro-batch 0: 32 samples
                └── ...

Data Sources
------------

FileSource
^^^^^^^^^^

Read from local files or cloud storage:

.. code-block:: python

   from distensor.data import FileSource

   source = FileSource(
       paths=["s3://bucket/data/*.jsonl"],
       format="jsonl",
       shuffle=True,
       seed=42,
   )

SyntheticSource
^^^^^^^^^^^^^^^

Generate synthetic data for testing:

.. code-block:: python

   from distensor.data import SyntheticSource

   source = SyntheticSource(
       num_samples=10000,
       sequence_length=512,
       vocab_size=32000,
   )

Streaming
---------

For large datasets, use streaming mode to avoid loading all data into memory:

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       streaming=True,           # Stream from source
       prefetch_batches=4,       # Prefetch for latency hiding
   )

Stateful Resume
---------------

Data loader state is saved with checkpoints for exact resume:

.. code-block:: python

   from distensor.checkpoint import save_checkpoint, load_checkpoint

   # Save includes data position
   save_checkpoint(
       model=model,
       optimizer=optimizer,
       path="checkpoint/step_1000",
       data_loader=loader,
   )

   # Resume from exact position
   load_checkpoint(
       model=model,
       optimizer=optimizer,
       path="checkpoint/step_1000",
       data_loader=loader,
   )

Custom Collation
----------------

Provide a custom collate function:

.. code-block:: python

   def collate_fn(batch):
       input_ids = torch.stack([b["input_ids"] for b in batch])
       labels = torch.stack([b["labels"] for b in batch])
       return {"input_ids": input_ids, "labels": labels}

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       collate_fn=collate_fn,
   )

See Also
--------

- :doc:`training-loop` - Using data with the Trainer
- :doc:`/runbooks/fault-management/checkpointing` - Saving data position
