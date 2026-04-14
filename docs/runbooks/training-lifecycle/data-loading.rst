Data Loading
============

Configure data pipelines for distributed training.

.. seealso::

   Module reference: :doc:`/modules/data`

DataLoader Overview
-------------------

:class:`~distensor.data.DataLoader` iterates a
:class:`~distensor.data.DataSource`, collates samples into global
batches, and exposes the gradient-accumulation layout derived from
``global_batch_size``, ``micro_batch_size``, and ``dp_degree``:

.. code-block:: python

   from distensor.data import DataLoader, FileSource

   source = FileSource("/data/train", pattern="*.pt", shuffle=True, seed=42)

   loader = DataLoader(
       source=source,
       global_batch_size=256,   # total samples per optimizer step
       micro_batch_size=32,     # samples per forward pass
       dp_degree=4,             # data-parallel replicas
       prefetch_batches=4,
   )

   print(loader.samples_per_dp)        # 64
   print(loader.gradient_accum_steps)  # 2

The loader validates that ``global_batch_size`` is divisible by
``dp_degree``, and that ``samples_per_dp`` (``global_batch_size //
dp_degree``) is divisible by ``micro_batch_size``.

Batch Splitting
---------------

``DataLoader`` yields global batches. The split across DP replicas and
micro-batches is performed downstream by ``forward_backward`` /
``PipelineScheduler``:

.. code-block:: text

   Global Batch (256 samples)
        ├── DP Replica 0: 64 samples
        │       ├── Micro-batch 0: 32 samples
        │       └── Micro-batch 1: 32 samples
        ├── DP Replica 1: 64 samples
        ├── DP Replica 2: 64 samples
        └── DP Replica 3: 64 samples

Data Sources
------------

FileSource
^^^^^^^^^^

:class:`~distensor.data.FileSource` reads from a single local
directory. Files are discovered with a glob pattern and sorted for
reproducibility; shuffle randomizes file order per epoch.

Supported extensions: ``.pt`` / ``.pth``, ``.safetensors``, ``.npy``,
``.jsonl``.

.. code-block:: python

   from distensor.data import FileSource

   source = FileSource(
       path="/data/train",
       pattern="shard_*.pt",
       shuffle=True,
       seed=42,
   )

   print(source.num_files)

Cloud object stores are not first-class sources. Mirror or mount them to
a local path first.

SyntheticSource
^^^^^^^^^^^^^^^

:class:`~distensor.data.SyntheticSource` generates deterministic
``input_ids`` / ``labels`` pairs for toy and integration tests:

.. code-block:: python

   from distensor.data import SyntheticSource

   source = SyntheticSource(
       total_samples=10_000,
       seq_len=512,
       vocab_size=32_000,
       seed=0,
   )

Prefetching
-----------

``DataLoader`` prefetches batches in background worker threads to hide
I/O latency. Set ``prefetch_batches=0`` to disable:

.. code-block:: python

   loader = DataLoader(
       source=source,
       global_batch_size=256,
       micro_batch_size=32,
       dp_degree=4,
       prefetch_batches=4,     # batches to prefetch
       num_workers=2,          # background I/O workers
       pin_memory=False,
   )

Stateful Resume
---------------

Both ``DataLoader`` and its underlying ``DataSource`` implement
``state_dict`` / ``load_state_dict``. Persist the loader's state dict
alongside model and optimizer state for exact resume:

.. code-block:: python

   # Save
   state = {
       "model":    dist_model.state_dict(),
       "optim":    optimizer.state_dict(),
       "loader":   loader.state_dict(),
   }
   torch.save(state, "checkpoint/step_1000.pt")

   # Restore
   state = torch.load("checkpoint/step_1000.pt", weights_only=True)
   dist_model.load_state_dict(state["model"])
   optimizer.load_state_dict(state["optim"])
   loader.load_state_dict(state["loader"])

Call ``loader.set_epoch(epoch)`` between epochs when using shuffling so
the underlying source reseeds deterministically.

Sample Format
-------------

Every source yields ``dict[str, torch.Tensor]`` samples. The default
collator (:func:`~distensor.data.collate_samples`) stacks same-keyed
tensors into a batch dict. Custom collation is not a ``DataLoader``
constructor parameter — preprocess the samples in your source (or wrap
it) before they reach the loader.

See Also
--------

- :doc:`training-loop` — feeding batches to the trainer
- :doc:`/runbooks/fault-management/checkpointing` — checkpoint layout
