"""Local cache management and remote API for weight storage.

Provides LRU cache for downloaded weight shards and API stub for
future remote cache service integration.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from distensor.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from distensor.weights.manifest import ShardManifest
    from distensor.weights.sources import WeightsSource


def _get_default_cache_dir() -> Path:
    """Get default cache directory.

    Uses XDG_CACHE_HOME if set, otherwise ~/.cache/distensor.
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "distensor"
    return Path.home() / ".cache" / "distensor"


@dataclass
class CacheEntry:
    """Metadata for a cached shard.

    Attributes:
        model_id: Model identifier
        pp_rank: Pipeline parallel rank
        tp_rank: Tensor parallel rank
        path: Path to cached file
        size_bytes: Size of the file
        created_at: Unix timestamp of creation
        last_accessed: Unix timestamp of last access
        checksum: SHA-256 checksum
    """

    model_id: str
    pp_rank: int
    tp_rank: int
    path: Path
    size_bytes: int
    created_at: float
    last_accessed: float
    checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "model_id": self.model_id,
            "pp_rank": self.pp_rank,
            "tp_rank": self.tp_rank,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheEntry:
        """Deserialize from dict."""
        return cls(
            model_id=data["model_id"],
            pp_rank=data["pp_rank"],
            tp_rank=data["tp_rank"],
            path=Path(data["path"]),
            size_bytes=data["size_bytes"],
            created_at=data["created_at"],
            last_accessed=data["last_accessed"],
            checksum=data.get("checksum", ""),
        )


class LocalCache:
    """Local shard cache with LRU eviction.

    Manages downloaded weight shards on local filesystem with
    automatic eviction when cache size exceeds limits.

    Attributes:
        cache_dir: Root directory for cache storage
        max_size_bytes: Maximum cache size before eviction
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        max_size_gb: float = 100.0,
    ) -> None:
        """Initialize local cache.

        Args:
            cache_dir: Cache directory (defaults to ~/.cache/distensor)
            max_size_gb: Maximum cache size in GB
        """
        self.cache_dir = cache_dir or _get_default_cache_dir()
        self.max_size_bytes = int(max_size_gb * 1e9)
        self._entries: dict[str, CacheEntry] = {}
        self._index_path = self.cache_dir / "cache_index.json"

        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load existing index
        self._load_index()

    def _entry_key(self, model_id: str, pp_rank: int, tp_rank: int) -> str:
        """Create unique key for a cache entry."""
        return f"{model_id}:pp{pp_rank}:tp{tp_rank}"

    def _load_index(self) -> None:
        """Load cache index from disk."""
        if not self._index_path.exists():
            return

        try:
            with self._index_path.open() as f:
                data = json.load(f)
            for entry_data in data.get("entries", []):
                entry = CacheEntry.from_dict(entry_data)
                # Verify file still exists
                if entry.path.exists():
                    key = self._entry_key(entry.model_id, entry.pp_rank, entry.tp_rank)
                    self._entries[key] = entry
        except (json.JSONDecodeError, KeyError):
            # Corrupted index, start fresh
            self._entries = {}

    def _save_index(self) -> None:
        """Save cache index to disk."""
        data = {
            "entries": [e.to_dict() for e in self._entries.values()],
            "total_size_bytes": self.current_size_bytes,
        }
        with self._index_path.open("w") as f:
            json.dump(data, f, indent=2)

    @property
    def current_size_bytes(self) -> int:
        """Current total size of cached files."""
        return sum(e.size_bytes for e in self._entries.values())

    def get_shard(
        self,
        model_id: str,
        pp_rank: int,
        tp_rank: int,
    ) -> Path | None:
        """Get path to a cached shard.

        Updates last_accessed timestamp for LRU tracking.

        Args:
            model_id: Model identifier
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank

        Returns:
            Path to cached shard, or None if not cached
        """
        key = self._entry_key(model_id, pp_rank, tp_rank)
        entry = self._entries.get(key)

        if entry is None:
            return None

        # Verify file exists
        if not entry.path.exists():
            del self._entries[key]
            self._save_index()
            return None

        # Update access time
        entry.last_accessed = time.time()
        self._save_index()

        return entry.path

    def store_shard(
        self,
        model_id: str,
        pp_rank: int,
        tp_rank: int,
        data: bytes,
        checksum: str = "",
    ) -> Path:
        """Store a shard in the cache.

        Args:
            model_id: Model identifier
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            data: Shard data bytes
            checksum: Optional checksum for verification

        Returns:
            Path to stored shard
        """
        # Ensure space is available
        self.evict_lru(len(data))

        # Create model directory
        model_dir = self.cache_dir / _sanitize_model_id(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Write shard file
        filename = f"pp{pp_rank}_tp{tp_rank}.safetensors"
        path = model_dir / filename
        with path.open("wb") as f:
            f.write(data)

        # Create entry
        now = time.time()
        entry = CacheEntry(
            model_id=model_id,
            pp_rank=pp_rank,
            tp_rank=tp_rank,
            path=path,
            size_bytes=len(data),
            created_at=now,
            last_accessed=now,
            checksum=checksum,
        )

        key = self._entry_key(model_id, pp_rank, tp_rank)
        self._entries[key] = entry
        self._save_index()

        return path

    def store_shard_from_file(
        self,
        model_id: str,
        pp_rank: int,
        tp_rank: int,
        source_path: Path,
        checksum: str = "",
    ) -> Path:
        """Store a shard by copying from a file.

        Args:
            model_id: Model identifier
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            source_path: Path to source file
            checksum: Optional checksum

        Returns:
            Path to stored shard
        """
        size = source_path.stat().st_size
        self.evict_lru(size)

        model_dir = self.cache_dir / _sanitize_model_id(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)

        filename = f"pp{pp_rank}_tp{tp_rank}.safetensors"
        dest_path = model_dir / filename
        shutil.copy2(source_path, dest_path)

        now = time.time()
        entry = CacheEntry(
            model_id=model_id,
            pp_rank=pp_rank,
            tp_rank=tp_rank,
            path=dest_path,
            size_bytes=size,
            created_at=now,
            last_accessed=now,
            checksum=checksum,
        )

        key = self._entry_key(model_id, pp_rank, tp_rank)
        self._entries[key] = entry
        self._save_index()

        return dest_path

    def evict_lru(self, needed_bytes: int) -> int:
        """Evict least recently used entries to free space.

        Args:
            needed_bytes: Bytes needed for new storage

        Returns:
            Number of bytes freed
        """
        freed = 0
        target = self.current_size_bytes + needed_bytes - self.max_size_bytes

        if target <= 0:
            return 0

        # Sort by last_accessed (oldest first)
        sorted_entries = sorted(
            self._entries.items(),
            key=lambda x: x[1].last_accessed,
        )

        for key, entry in sorted_entries:
            if freed >= target:
                break

            # Delete file
            if entry.path.exists():
                entry.path.unlink()
                freed += entry.size_bytes

            del self._entries[key]

        self._save_index()
        return freed

    def delete_model(self, model_id: str) -> int:
        """Delete all cached shards for a model.

        Args:
            model_id: Model identifier

        Returns:
            Number of bytes freed
        """
        freed = 0
        keys_to_delete = []

        for key, entry in self._entries.items():
            if entry.model_id == model_id:
                if entry.path.exists():
                    entry.path.unlink()
                    freed += entry.size_bytes
                keys_to_delete.append(key)

        for key in keys_to_delete:
            del self._entries[key]

        # Remove model directory if empty
        model_dir = self.cache_dir / _sanitize_model_id(model_id)
        if model_dir.exists() and not any(model_dir.iterdir()):
            model_dir.rmdir()

        self._save_index()
        return freed

    def list_models(self) -> list[str]:
        """List all cached model IDs.

        Returns:
            List of unique model identifiers
        """
        return list({e.model_id for e in self._entries.values()})

    def get_model_size(self, model_id: str) -> int:
        """Get total cached size for a model.

        Args:
            model_id: Model identifier

        Returns:
            Total size in bytes
        """
        return sum(
            e.size_bytes for e in self._entries.values() if e.model_id == model_id
        )

    def clear(self) -> int:
        """Clear entire cache.

        Returns:
            Number of bytes freed
        """
        freed = self.current_size_bytes

        for entry in self._entries.values():
            if entry.path.exists():
                entry.path.unlink()

        self._entries = {}
        self._save_index()

        return freed


def _sanitize_model_id(model_id: str) -> str:
    """Sanitize model ID for use as directory name."""
    return model_id.replace("/", "__").replace(":", "_")


@dataclass
class ModelInfo:
    """Information about a model in the cache.

    Attributes:
        model_id: Model identifier
        source: Original weights source
        shards: Number of cached shards
        total_size_bytes: Total size of all shards
        configurations: List of available (tp, pp) configurations
        created_at: Unix timestamp of first shard
    """

    model_id: str
    source: str
    shards: int
    total_size_bytes: int
    configurations: list[tuple[int, int]] = field(default_factory=list)
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "model_id": self.model_id,
            "source": self.source,
            "shards": self.shards,
            "total_size_bytes": self.total_size_bytes,
            "configurations": self.configurations,
            "created_at": self.created_at,
        }


class ModelsAPI:
    """Public API for model cache operations.

    Provides high-level interface: ds.models.{upload, list, delete, get_info}

    This is a stub for future remote cache service integration.
    Currently operates on local cache only.
    """

    def __init__(self, cache: LocalCache | None = None) -> None:
        """Initialize models API.

        Args:
            cache: Local cache instance (creates default if None)
        """
        self._cache = cache or LocalCache()
        self._remote_url: str | None = None

    def configure_remote(self, url: str, _api_key: str | None = None) -> None:
        """Configure remote cache service.

        Args:
            url: Remote cache service URL
            _api_key: Optional API key for authentication (not yet used)

        Note:
            Remote functionality is not yet implemented.
        """
        self._remote_url = url
        # Future: store _api_key securely

    def upload(
        self,
        source: WeightsSource,
        destination: str | None = None,
        _pre_shard: list[tuple[int, int]] | None = None,
    ) -> str:
        """Upload model weights to cache.

        Args:
            source: Weights source to upload from
            destination: Optional destination model ID
            _pre_shard: Optional list of (tp_degree, pp_degree) to pre-shard for (not yet used)

        Returns:
            Model ID in the cache

        Raises:
            ConfigurationError: If upload fails
        """
        # Get model ID
        model_id = destination
        if model_id is None:
            source_dict = source.to_dict()
            model_id = source_dict.get("model_id") or source_dict.get("path", "unknown")

        if not model_id:
            raise ConfigurationError(
                "Could not determine model ID from source",
                {"source": source.to_dict()},
            )

        # Future: implement actual upload logic with sharding
        # For now, just validate the source is accessible
        try:
            source.get_config()
        except Exception as e:
            raise ConfigurationError(
                f"Failed to access source: {e}",
                {"source": source.to_dict()},
            ) from e

        return model_id

    def list(self) -> list[ModelInfo]:
        """List all models in the cache.

        Returns:
            List of ModelInfo for each cached model
        """
        result = []

        for model_id in self._cache.list_models():
            size = self._cache.get_model_size(model_id)

            # Count shards and find configurations
            shards = 0
            configs: set[tuple[int, int]] = set()
            created = float("inf")

            for entry in self._cache._entries.values():
                if entry.model_id == model_id:
                    shards += 1
                    configs.add((entry.tp_rank + 1, entry.pp_rank + 1))
                    created = min(created, entry.created_at)

            result.append(
                ModelInfo(
                    model_id=model_id,
                    source="local",
                    shards=shards,
                    total_size_bytes=size,
                    configurations=list(configs),
                    created_at=created if created != float("inf") else 0.0,
                )
            )

        return result

    def delete(self, model_id: str) -> bool:
        """Delete a model from the cache.

        Args:
            model_id: Model identifier

        Returns:
            True if model was deleted
        """
        freed = self._cache.delete_model(model_id)
        return freed > 0

    def get_info(self, model_id: str) -> ModelInfo | None:
        """Get information about a cached model.

        Args:
            model_id: Model identifier

        Returns:
            ModelInfo or None if not found
        """
        for info in self.list():
            if info.model_id == model_id:
                return info
        return None

    def get_manifest(self, model_id: str) -> ShardManifest | None:
        """Get manifest for a cached model.

        Args:
            model_id: Model identifier

        Returns:
            ShardManifest or None if not found
        """
        from distensor.weights.manifest import ShardConfig, ShardInfo, ShardManifest

        info = self.get_info(model_id)
        if info is None:
            return None

        # Build manifest from cache entries
        shards = []
        for entry in self._cache._entries.values():
            if entry.model_id == model_id:
                shards.append(
                    ShardInfo(
                        file=str(entry.path),
                        pp_rank=entry.pp_rank,
                        tp_rank=entry.tp_rank,
                        layers=[],
                        size_bytes=entry.size_bytes,
                        checksum=entry.checksum,
                    )
                )

        # Determine config from shards
        tp_degree = max((s.tp_rank for s in shards), default=0) + 1
        pp_degree = max((s.pp_rank for s in shards), default=0) + 1

        config = ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree)
        return ShardManifest(
            model_id=model_id,
            config=config,
            shards=shards,
            total_size_bytes=info.total_size_bytes,
        )


# Global default cache instance
_default_cache: LocalCache | None = None


def get_cache() -> LocalCache:
    """Get the default local cache instance.

    Returns:
        LocalCache instance
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = LocalCache()
    return _default_cache


def get_models_api() -> ModelsAPI:
    """Get the models API instance.

    Returns:
        ModelsAPI instance using default cache
    """
    return ModelsAPI(get_cache())

