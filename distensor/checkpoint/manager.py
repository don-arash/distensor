"""Checkpoint manager for high-level save/load operations.

Provides the main API for checkpoint operations, handling storage backend
selection and coordinating distributed save/load.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from distensor.checkpoint.distributed import (
    DistributedCheckpointer,
)
from distensor.checkpoint.manifest import (
    MANIFEST_FILENAME,
    CheckpointManifest,
)
from distensor.checkpoint.storage import (
    CompressionType,
    GCSStorage,
    LocalStorage,
    S3Storage,
    StorageBackend,
)
from distensor.core.exceptions import CheckpointError

if TYPE_CHECKING:
    from distensor.data import DataLoader
    from distensor.nn import DistributedModel
    from distensor.optim import DistributedOptimizer

logger = logging.getLogger(__name__)


@dataclass
class CheckpointOptions:
    """Options for checkpoint save operations.

    Attributes:
        save_optimizer_state: Whether to include optimizer state
        save_scheduler_state: Whether to include LR scheduler state
        compression: Compression type for shard files
        async_save: Whether to save asynchronously (not yet implemented)
    """

    save_optimizer_state: bool = True
    save_scheduler_state: bool = True
    compression: CompressionType = CompressionType.NONE
    async_save: bool = False


@dataclass
class CheckpointLoadOptions:
    """Options for checkpoint load operations.

    Attributes:
        load_optimizer_state: Whether to load optimizer state
        load_scheduler_state: Whether to load LR scheduler state
        strict: Whether to require exact key match
    """

    load_optimizer_state: bool = True
    load_scheduler_state: bool = True
    strict: bool = True


class CheckpointManager:
    """High-level checkpoint management.

    Coordinates checkpoint save and load operations, selecting the
    appropriate storage backend based on the checkpoint path.

    Example:
        >>> manager = CheckpointManager()
        >>> manager.save(model, optimizer, "checkpoints/step_1000")
        >>> manager.load(model, optimizer, "checkpoints/step_1000")
    """

    def __init__(
        self,
        default_compression: CompressionType = CompressionType.NONE,
    ) -> None:
        """Initialize checkpoint manager.

        Args:
            default_compression: Default compression for new checkpoints
        """
        self._default_compression = default_compression
        self._checkpointers: dict[str, DistributedCheckpointer] = {}

    def save(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer | None,
        path: str,
        data_loader: DataLoader | None = None,
        extra: dict[str, Any] | None = None,
        options: CheckpointOptions | None = None,
    ) -> CheckpointManifest:
        """Save a checkpoint.

        Saves model state, optimizer state (optional), and training position
        to the specified path. The storage backend is determined automatically
        from the path prefix (s3://, gs://, or local).

        Args:
            model: DistributedModel to save
            optimizer: Optional DistributedOptimizer to save
            path: Checkpoint path (local path or cloud URL)
            data_loader: Optional DataLoader for position state
            extra: Optional user metadata dict
            options: Save options (compression, etc.)

        Returns:
            CheckpointManifest describing the saved checkpoint

        Raises:
            CheckpointError: If save fails
        """
        options = options or CheckpointOptions()

        # Get storage backend and checkpoint directory
        storage, checkpoint_dir = self._get_storage_for_path(path)

        # Get or create checkpointer
        checkpointer = self._get_checkpointer(
            storage,
            options.compression or self._default_compression,
        )

        # Get step from model or optimizer
        step = self._get_current_step(model, optimizer)

        # Determine which optimizer to save
        opt_to_save = optimizer if options.save_optimizer_state else None

        # Perform save
        result = checkpointer.save_local(
            model=model,
            optimizer=opt_to_save,
            checkpoint_dir=checkpoint_dir,
            step=step,
            data_loader=data_loader,
            extra=extra,
        )

        if not result.success:
            raise CheckpointError(
                f"Checkpoint save failed: {len(result.failed_shards)} shards failed",
                {"failed_shards": result.failed_shards},
            )

        logger.info(
            f"Saved checkpoint to {path} (step={step}, "
            f"size={result.manifest.total_size_bytes()} bytes, "
            f"duration={result.save_duration_ms:.1f}ms)"
        )

        return result.manifest

    def load(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer | None,
        path: str,
        data_loader: DataLoader | None = None,
        options: CheckpointLoadOptions | None = None,
    ) -> dict[str, Any]:
        """Load a checkpoint.

        Restores model state, optimizer state (optional), and training position
        from the specified path.

        Args:
            model: DistributedModel to load into
            optimizer: Optional DistributedOptimizer to load into
            path: Checkpoint path (local path or cloud URL)
            data_loader: Optional DataLoader to restore position
            options: Load options (strict mode, etc.)

        Returns:
            Dict with extra metadata from checkpoint

        Raises:
            CheckpointError: If load fails
        """
        options = options or CheckpointLoadOptions()

        # Get storage backend and checkpoint directory
        storage, checkpoint_dir = self._get_storage_for_path(path)

        # Create checkpointer (compression doesn't matter for load)
        checkpointer = DistributedCheckpointer(storage, CompressionType.NONE)

        # Determine which optimizer to load
        opt_to_load = optimizer if options.load_optimizer_state else None

        # Perform load
        result = checkpointer.load_local(
            model=model,
            optimizer=opt_to_load,
            checkpoint_dir=checkpoint_dir,
            data_loader=data_loader,
            strict=options.strict,
        )

        if not result.success:
            raise CheckpointError(
                "Checkpoint load failed",
                {
                    "missing_keys": result.missing_keys,
                    "unexpected_keys": result.unexpected_keys,
                },
            )

        # Log load info
        if result.missing_keys:
            logger.warning(f"Missing keys during load: {result.missing_keys}")
        if result.unexpected_keys:
            logger.warning(f"Unexpected keys during load: {result.unexpected_keys}")

        logger.info(
            f"Loaded checkpoint from {path} (step={result.step}, "
            f"duration={result.load_duration_ms:.1f}ms)"
        )

        # Read manifest to get extra metadata
        manifest_path = f"{checkpoint_dir}/{MANIFEST_FILENAME}"
        try:
            manifest_data = storage.read(manifest_path)
            manifest = CheckpointManifest.from_json(manifest_data.decode("utf-8"))
            return dict(manifest.metadata)
        except Exception:
            return {}

    def list_checkpoints(self, path: str) -> list[CheckpointManifest]:
        """List checkpoints at a path.

        Args:
            path: Path prefix to search

        Returns:
            List of checkpoint manifests found
        """
        storage, prefix = self._get_storage_for_path(path)

        # Find all manifest files
        manifests = []
        files = storage.list(prefix)

        for file_path in files:
            if file_path.endswith(MANIFEST_FILENAME):
                try:
                    data = storage.read(file_path)
                    manifest = CheckpointManifest.from_json(data.decode("utf-8"))
                    manifests.append(manifest)
                except Exception as e:
                    logger.warning(f"Failed to read manifest {file_path}: {e}")

        # Sort by step
        manifests.sort(key=lambda m: m.step, reverse=True)
        return manifests

    def delete_checkpoint(self, path: str) -> bool:
        """Delete a checkpoint.

        Args:
            path: Checkpoint path

        Returns:
            True if deleted successfully
        """
        storage, checkpoint_dir = self._get_storage_for_path(path)

        try:
            storage.delete(checkpoint_dir)
            logger.info(f"Deleted checkpoint at {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete checkpoint at {path}: {e}")
            return False

    def _get_storage_for_path(self, path: str) -> tuple[StorageBackend, str]:
        """Get storage backend and relative path for a checkpoint path.

        Args:
            path: Full checkpoint path

        Returns:
            Tuple of (StorageBackend, checkpoint_directory)
        """
        # Handle cloud paths
        if path.startswith("s3://"):
            parts = path[5:].split("/", 1)
            bucket = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""
            return S3Storage(bucket=bucket), prefix

        if path.startswith("gs://"):
            parts = path[5:].split("/", 1)
            bucket = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""
            return GCSStorage(bucket=bucket), prefix

        # Local path
        if path.startswith("file://"):
            path = path[7:]

        path_obj = Path(path)
        # For local, use parent as root so we can create the checkpoint dir
        return LocalStorage(path_obj.parent), path_obj.name

    def _get_checkpointer(
        self,
        storage: StorageBackend,
        compression: CompressionType,
    ) -> DistributedCheckpointer:
        """Get or create a checkpointer for the storage."""
        key = f"{id(storage)}_{compression.value}"
        if key not in self._checkpointers:
            self._checkpointers[key] = DistributedCheckpointer(
                storage=storage,
                compression=compression,
            )
        return self._checkpointers[key]

    def _get_current_step(
        self,
        model: DistributedModel,
        optimizer: DistributedOptimizer | None,
    ) -> int:
        """Get current training step from model or optimizer."""
        # Try optimizer first
        if optimizer is not None:
            return optimizer.step_count

        # Fall back to model step
        if hasattr(model, "_step"):
            return model._step

        return 0


# Global checkpoint manager instance
_default_manager: CheckpointManager | None = None


def get_checkpoint_manager() -> CheckpointManager:
    """Get the default checkpoint manager instance."""
    global _default_manager
    if _default_manager is None:
        _default_manager = CheckpointManager()
    return _default_manager


def save_checkpoint(
    model: DistributedModel,
    optimizer: DistributedOptimizer | None,
    path: str,
    data_loader: DataLoader | None = None,
    extra: dict[str, Any] | None = None,
) -> CheckpointManifest:
    """Save a distributed checkpoint.

    Convenience function that uses the default checkpoint manager.

    Args:
        model: DistributedModel to save
        optimizer: Optional DistributedOptimizer to save
        path: Checkpoint path (local path or cloud URL)
        data_loader: Optional DataLoader for position state
        extra: Optional user metadata dict

    Returns:
        CheckpointManifest describing the saved checkpoint

    Example:
        >>> from distensor.checkpoint import save_checkpoint
        >>> manifest = save_checkpoint(model, optimizer, "checkpoints/step_1000")
    """
    manager = get_checkpoint_manager()
    return manager.save(model, optimizer, path, data_loader, extra)


def load_checkpoint(
    model: DistributedModel,
    optimizer: DistributedOptimizer | None,
    path: str,
    data_loader: DataLoader | None = None,
) -> dict[str, Any]:
    """Load a distributed checkpoint.

    Convenience function that uses the default checkpoint manager.

    Args:
        model: DistributedModel to load into
        optimizer: Optional DistributedOptimizer to load into
        path: Checkpoint path (local path or cloud URL)
        data_loader: Optional DataLoader to restore position

    Returns:
        Dict with extra metadata from checkpoint

    Example:
        >>> from distensor.checkpoint import load_checkpoint
        >>> extra = load_checkpoint(model, optimizer, "checkpoints/step_1000")
    """
    manager = get_checkpoint_manager()
    return manager.load(model, optimizer, path, data_loader)


