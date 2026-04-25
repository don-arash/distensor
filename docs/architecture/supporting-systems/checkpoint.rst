Checkpoint Architecture
=======================

Distributed checkpoint save and load. See
:doc:`/runbooks/fault-management/checkpointing` for the user-facing guide
and :doc:`/architecture/data-plane/numerical-correctness` for the end-to-end
numerical validation scenario that exercises this path.

.. seealso::

   Module reference: :doc:`/modules/checkpoint`

Two Save Paths
--------------

The checkpoint module exposes a single public entry point
(``save_checkpoint`` / ``trainer.save_checkpoint``), but internally
selects one of two implementations based on whether live workers are
attached to the caller:

.. mermaid::

   flowchart TB
       User["User code"] --> TSC["trainer.save_checkpoint(path)"]
       TSC --> Check{{"_client_managers populated<br/>AND _topology set?"}}
       Check -- "yes" --> SD["DistributedCheckpointer.save_distributed"]
       Check -- "no" --> SL["CheckpointManager.save<br/>→ save_local"]

       subgraph DistPath["Distributed path — real per-worker state"]
           SD --> Gather["For each worker in topology:<br/>SaveCheckpointShard gRPC"]
           Gather --> Workers[("Shared checkpoint volume<br/>dp{i}_tp{j}_pp{k}/model_*.pt")]
           Gather --> Manifest["Write manifest.json<br/>tagged with topology coords"]
       end

       subgraph LocalPath["Local path — single-process only"]
           SL --> Driver["model.state_dict() on driver<br/>(initial weights if distributed run)"]
           Driver --> LocalLayout[("model/pp{i}_tp{j}.pt")]
       end

       style DistPath fill:#e8f5e9
       style LocalPath fill:#fff3e0

Why two paths? In a real distributed run the driver only holds the
**initial** model weights used at compile time — those weights are
shipped to workers via ``StageCompiler`` + ``LoadModelShard``, after
which the driver never receives updates. Calling
``model.state_dict()`` on the driver post-training returns stale initial
weights, so ``save_local`` cannot be used to persist training progress
for a distributed job. ``save_distributed`` exists precisely to gather
each worker's live post-step shard via the ``SaveCheckpointShard`` gRPC.

The routing selector lives in ``Trainer.save_checkpoint`` — only the
``Trainer`` has the worker connections (``_client_managers``) and the
topology assignment (``_topology``) needed to reach the distributed
path. The module-level ``save_checkpoint()`` convenience function and
``CheckpointManager.save()`` always route through ``save_local``, which
is correct for single-process mode and for offline tooling but wrong
for a live distributed run.

save_distributed Sequence
-------------------------

.. mermaid::

   sequenceDiagram
       participant T as Trainer
       participant DC as DistributedCheckpointer
       participant W0 as Worker 0
       participant W1 as Worker 1
       participant Vol as Shared volume
       participant S as LocalStorage

       T->>DC: save_distributed(worker_clients, topology, dir, step)
       loop per worker
           DC->>W0: SaveCheckpointShard(checkpoint_id, destination=dir/dp{i}_tp{j}_pp{k})
           W0->>Vol: torch.save(shard.state_dict(), .pt)
           W0-->>DC: ShardLocation(path, size, checksum, stage_id, dp_rank, tp_rank)
           DC->>W1: SaveCheckpointShard(...)
           W1->>Vol: torch.save(...)
           W1-->>DC: ShardLocation(...)
       end
       Note over DC: Each ShardLocation carries its writing worker's<br/>(stage_id, dp_rank, tp_rank) natively. When a<br/>topology is provided, it is used as the authoritative<br/>source for those coords; otherwise the worker's<br/>self-reported values populate the manifest.
       alt All workers succeeded
           DC->>S: write_atomic(dir/manifest.json)
           DC-->>T: DistributedSaveResult(success=True, manifest)
       else Any worker failed
           DC-->>T: DistributedSaveResult(success=False, failed_shards)
           Note over T: Raise CheckpointError — orphan<br/>shard files are left on disk<br/>for post-mortem inspection.
       end

The save is a **single pass**: one ``SaveCheckpointShard`` gRPC per
worker, sequentially (to preserve gRPC back-pressure), followed by a
single atomic manifest write if every worker succeeded. The
``PrepareCheckpoint`` and ``FinalizeCheckpoint`` RPCs defined in
``distensor/proto/services.proto`` are reserved extension points for a
future 2-phase-commit variant — the current save path does not invoke
them, and there is no multi-phase commit protocol on the critical
path today.

Retry logic sits one level down in
``WorkerClient.save_checkpoint_shard`` (``distensor/comm/grpc_client.py``),
which does bounded exponential backoff on transient gRPC failures before
propagating the error back to ``save_distributed``.

Checkpoint Structure (distributed path)
---------------------------------------

``save_distributed`` writes one directory per
``(dp_rank, tp_rank, pp_stage)`` topology coordinate, so the on-disk
layout encodes the topology even if the manifest is lost:

.. code-block:: text

    checkpoint_step_1000/
    ├── manifest.json                       # Manifest with DP/TP/PP degrees
    ├── dp0_tp0_pp0/
    │   ├── model_worker_0.pt               # Worker 0: DP=0 TP=0 PP=0
    │   └── optimizer_worker_0.pt
    ├── dp0_tp1_pp0/
    │   ├── model_worker_1.pt               # Worker 1: DP=0 TP=1 PP=0
    │   └── optimizer_worker_1.pt
    ├── dp0_tp0_pp1/
    │   ├── model_worker_2.pt               # Worker 2: DP=0 TP=0 PP=1
    │   └── optimizer_worker_2.pt
    ├── dp0_tp1_pp1/ …
    ├── dp1_tp0_pp0/ …
    ├── dp1_tp1_pp0/ …
    ├── dp1_tp0_pp1/ …
    └── dp1_tp1_pp1/ …

Each shard's state_dict uses FX-flat sanitized keys (e.g.
``layers__0.weight`` rather than ``layers.0.weight``) because the
worker holds a deserialized FX ``GraphModule`` whose children are
registered at the flat root. Consumers that want to merge shards back
into a single source-named state dict should drive the reconstruction
logic in :func:`sandbox.state_gather.reconstruct_state_dict`, which
handles TP concat, DP replica verification, PP union, and un-sanitization.

Checkpoint Structure (local path)
---------------------------------

The single-process ``save_local`` path uses a flatter layout and is
only invoked when no workers are attached (tests, offline conversion,
single-process dev loops):

.. code-block:: text

    checkpoint_step_1000/
    ├── manifest.json
    ├── model/
    │   └── pp0_tp0.pt                      # Full driver-side state_dict
    └── optimizer/
        └── pp0_tp0.pt                      # Optimizer state (if requested)

``save_local`` writes exactly one model shard (and, if requested, one
optimizer shard) at the canonical ``(stage 0, tp 0)`` coordinates.
Local mode is single-process single-shard by definition; the earlier
implementation looped ``pipeline_parallel x tensor_parallel`` and left
every non-``(0,0)`` cell as an empty-dict placeholder, which confused
readers for no benefit. The load path (``load_local``) still merges
shards via ``dict.update`` so checkpoints written by the old layout
continue to deserialize correctly.

CheckpointManifest
------------------

Tracks all checkpoint metadata. The ``model_info`` degrees and every
``ShardFileInfo`` are populated from the :class:`TopologyAssignment`
when ``save_distributed`` runs, so readers can map shards back to
their writing worker without cross-referencing external state:

.. code-block:: python

   @dataclass
   class CheckpointManifest:
       step: int
       created_at: datetime
       model_info: ModelCheckpointInfo       # DP/TP/PP degrees from topology
       shard_files: list[ShardFileInfo]       # Tagged with (stage_id, dp_rank, tp_rank)
       optimizer_state_files: list[ShardFileInfo]
       training_state: TrainingState
       metadata: dict[str, str]

StorageBackend
--------------

Abstract interface for checkpoint storage:

.. code-block:: python

   class StorageBackend(ABC):
       def write(self, path: str, data: bytes) -> None: ...
       def write_atomic(self, path: str, data: bytes) -> None: ...
       def read(self, path: str) -> bytes: ...
       def list(self, prefix: str) -> list[str]: ...
       def exists(self, path: str) -> bool: ...
       def delete(self, path: str) -> None: ...
       def rename(self, src: str, dst: str) -> None: ...

Implementations:

- ``LocalStorage``: Local filesystem (used by the sandbox's shared ``/checkpoints`` volume)
- ``S3Storage``: Amazon S3
- ``GCSStorage``: Google Cloud Storage

When ``Trainer._save_distributed_checkpoint`` routes through
``save_distributed`` for a local sandbox run, it builds a
``LocalStorage`` rooted at ``Path("/")`` so the absolute
``checkpoint_dir`` passes through the storage backend unchanged.

Format Conversion
-----------------

Convert between disTensor sharded format and HuggingFace:

.. code-block:: python

   from distensor.checkpoint import convert_to_huggingface

   convert_to_huggingface(
       checkpoint_path="/checkpoints/step_1000",
       output_path="/models/my_model.safetensors",
   )

Numerical Validation
--------------------

The sandbox scenario
:doc:`/architecture/data-plane/numerical-correctness` runs one seeded
distributed training step through the full stack (Docker workers,
gRPC, real TP/PP/DP sync executors, real ``DistributedOptimizer``),
drives ``trainer.save_checkpoint`` to exercise the distributed save
path, walks the manifest via
:func:`sandbox.state_gather.reconstruct_state_dict`, and asserts the
recovered post-step weights match a single-process ``torch`` reference
to floating-point noise. It is the load-bearing check that the whole
checkpoint save path is persisting real post-step state rather than
silently falling through to ``save_local``.

See Also
--------

- :doc:`/runbooks/fault-management/checkpointing` — user-facing save/load guide
- :doc:`/runbooks/fault-management/recovery` — recovery procedures
- :doc:`/architecture/data-plane/numerical-correctness` — end-to-end numerical validation
