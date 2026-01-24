Checkpoint Architecture
=======================

Distributed checkpoint save and load.

.. seealso::

   Module reference: :doc:`/modules/checkpoint`

Overview
--------

.. mermaid::

   flowchart TB
       subgraph Checkpoint["Checkpoint Architecture"]
           CM[CheckpointManager]
           DC[DistributedCheckpointer]
           P1["Phase 1: Prepare<br/>(all workers ack)"]
           P2["Phase 2: Save<br/>(parallel atomic writes)"]
           P3["Phase 3: Finalize<br/>(commit/rollback)"]
           
           subgraph Storage["StorageBackend"]
               LS[LocalStorage]
               S3[S3Storage]
               GCS[GCSStorage]
           end
           
           CM --> DC
           DC --> P1
           DC --> P2
           DC --> P3
           P2 --> Storage
       end
       
       style Checkpoint fill:#e3f2fd
       style Storage fill:#e8f5e9

3-Phase Commit Protocol
-----------------------

Ensures atomicity for distributed checkpoints:

.. mermaid::

   sequenceDiagram
       participant C as Coordinator
       participant W0 as Worker 0
       participant W1 as Worker 1
       participant WN as Worker N
       
       Note over C,WN: Phase 1: Prepare
       C->>W0: PrepareCheckpoint
       C->>W1: PrepareCheckpoint
       C->>WN: PrepareCheckpoint
       W0-->>C: ready=True
       W1-->>C: ready=True
       WN-->>C: ready=True
       
       Note over C,WN: Phase 2: Save
       C->>W0: SaveCheckpointShard
       C->>W1: SaveCheckpointShard
       C->>WN: SaveCheckpointShard
       Note over W0,WN: Write to .tmp/, compute checksums
       W0-->>C: success
       W1-->>C: success
       WN-->>C: success
       
       Note over C,WN: Phase 3: Finalize
       alt All succeeded
           C->>W0: FinalizeCheckpoint(commit=True)
           C->>W1: FinalizeCheckpoint(commit=True)
           C->>WN: FinalizeCheckpoint(commit=True)
           Note over W0,WN: rename .tmp/ → final
           Note over C: write manifest.json
       else Any failed
           C->>W0: FinalizeCheckpoint(commit=False)
           C->>W1: FinalizeCheckpoint(commit=False)
           C->>WN: FinalizeCheckpoint(commit=False)
           Note over W0,WN: delete .tmp/
       end

Checkpoint Structure
--------------------

.. code-block:: text

    checkpoint_step_1000/
    ├── manifest.json                  # Metadata (required)
    ├── model/
    │   ├── pp0_tp0.safetensors       # Stage 0, TP rank 0
    │   ├── pp0_tp1.safetensors       # Stage 0, TP rank 1
    │   ├── pp1_tp0.safetensors       # Stage 1, TP rank 0
    │   └── pp1_tp1.safetensors       # Stage 1, TP rank 1
    └── optimizer/
        ├── pp0_tp0.pt                # Optimizer state (same sharding)
        └── ...

CheckpointManifest
------------------

Tracks all checkpoint metadata:

.. code-block:: python

   @dataclass
   class CheckpointManifest:
       step: int
       created_at: datetime
       model_info: ModelCheckpointInfo
       shard_files: list[ShardFileInfo]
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

- ``LocalStorage``: Local filesystem
- ``S3Storage``: Amazon S3
- ``GCSStorage``: Google Cloud Storage

Format Conversion
-----------------

Convert between disTensor sharded format and HuggingFace:

.. code-block:: python

   from distensor.checkpoint import convert_to_huggingface

   convert_to_huggingface(
       checkpoint_path="/checkpoints/step_1000",
       output_path="/models/my_model.safetensors",
   )

See Also
--------

- :doc:`/runbooks/fault-management/checkpointing` - User guide
- :doc:`/runbooks/fault-management/recovery` - Recovery procedures
