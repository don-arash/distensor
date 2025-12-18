"""Distributed checkpoint management for disTensor.

This module provides checkpoint save and load functionality for distributed
training. Checkpoints include model state, optimizer state, and training
position (step, epoch, data loader state).

Key functions:
- save_checkpoint: Save distributed checkpoint to local/S3/GCS
- load_checkpoint: Load checkpoint and restore training state

Example:
    Basic checkpoint usage:

    >>> import distensor as ds
    >>> from distensor.checkpoint import save_checkpoint, load_checkpoint
    >>>
    >>> # Save checkpoint
    >>> manifest = save_checkpoint(
    ...     model=dist_model,
    ...     optimizer=dist_optimizer,
    ...     path="checkpoints/step_1000",
    ...     data_loader=loader,
    ...     extra={"best_loss": 0.5},
    ... )
    >>>
    >>> # Load checkpoint
    >>> extra = load_checkpoint(
    ...     model=dist_model,
    ...     optimizer=dist_optimizer,
    ...     path="checkpoints/step_1000",
    ...     data_loader=loader,
    ... )
    >>> print(extra["best_loss"])  # 0.5
"""

from distensor.checkpoint.conversion import (
    convert_from_huggingface,
    convert_to_huggingface,
    merge_shards,
    split_checkpoint,
)
from distensor.checkpoint.distributed import (
    DistributedCheckpointer,
    DistributedLoadResult,
    DistributedSaveResult,
    ShardSaveResult,
    create_checkpointer,
)
from distensor.checkpoint.manager import (
    CheckpointLoadOptions,
    CheckpointManager,
    CheckpointOptions,
    get_checkpoint_manager,
    load_checkpoint,
    save_checkpoint,
)
from distensor.checkpoint.manifest import (
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    CheckpointManifest,
    ModelCheckpointInfo,
    ShardFileInfo,
    TrainingState,
    compute_checksum,
    create_shard_filename,
    parse_shard_filename,
    verify_checksum,
)
from distensor.checkpoint.storage import (
    CompressionType,
    GCSStorage,
    LocalStorage,
    S3Storage,
    StorageBackend,
    compress_data,
    decompress_data,
    get_storage_backend,
)

__all__ = [
    "MANIFEST_FILENAME",
    "MANIFEST_VERSION",
    "CheckpointLoadOptions",
    "CheckpointManager",
    "CheckpointManifest",
    "CheckpointOptions",
    "CompressionType",
    "DistributedCheckpointer",
    "DistributedLoadResult",
    "DistributedSaveResult",
    "GCSStorage",
    "LocalStorage",
    "ModelCheckpointInfo",
    "S3Storage",
    "ShardFileInfo",
    "ShardSaveResult",
    "StorageBackend",
    "TrainingState",
    "compress_data",
    "compute_checksum",
    "convert_from_huggingface",
    "convert_to_huggingface",
    "create_checkpointer",
    "create_shard_filename",
    "decompress_data",
    "get_checkpoint_manager",
    "get_storage_backend",
    "load_checkpoint",
    "merge_shards",
    "parse_shard_filename",
    "save_checkpoint",
    "split_checkpoint",
    "verify_checksum",
]

