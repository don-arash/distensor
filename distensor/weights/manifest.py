"""Shard manifest format for distributed weight storage.

Defines the schema for weight shard manifests that describe how model weights
are partitioned across files for different TP/PP configurations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path  # noqa: TC003  # Used at runtime in save/load/checksum
from typing import Any


@dataclass
class ShardConfig:
    """Configuration for weight sharding.

    Attributes:
        tp_degree: Tensor parallel degree
        pp_degree: Pipeline parallel degree
        dtype: Data type for weights (e.g., "float16", "bfloat16")
    """

    tp_degree: int = 1
    pp_degree: int = 1
    dtype: str = "float16"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "tp_degree": self.tp_degree,
            "pp_degree": self.pp_degree,
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardConfig:
        """Deserialize from dict."""
        return cls(
            tp_degree=data.get("tp_degree", 1),
            pp_degree=data.get("pp_degree", 1),
            dtype=data.get("dtype", "float16"),
        )


@dataclass
class ShardInfo:
    """Information about a single weight shard file.

    Attributes:
        file: Filename or path of the shard
        pp_rank: Pipeline parallel rank (stage index)
        tp_rank: Tensor parallel rank
        layers: List of layer name patterns in this shard
        size_bytes: Size of the shard file in bytes
        checksum: SHA-256 checksum of the file
        tensor_count: Number of tensors in this shard
    """

    file: str
    pp_rank: int
    tp_rank: int
    layers: list[str]
    size_bytes: int
    checksum: str
    tensor_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "file": self.file,
            "pp_rank": self.pp_rank,
            "tp_rank": self.tp_rank,
            "layers": self.layers,
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "tensor_count": self.tensor_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardInfo:
        """Deserialize from dict."""
        return cls(
            file=data["file"],
            pp_rank=data["pp_rank"],
            tp_rank=data["tp_rank"],
            layers=data.get("layers", []),
            size_bytes=data.get("size_bytes", 0),
            checksum=data.get("checksum", ""),
            tensor_count=data.get("tensor_count", 0),
        )

    def verify_checksum(self, path: Path) -> bool:
        """Verify file checksum matches.

        Args:
            path: Path to the shard file

        Returns:
            True if checksum matches
        """
        if not self.checksum:
            return True

        computed = compute_file_checksum(path)
        return computed == self.checksum


@dataclass
class ShardManifest:
    """Manifest describing all shards for a model.

    Contains metadata about how a model's weights are partitioned across
    multiple files for distributed loading.

    Attributes:
        model_id: Model identifier
        config: Shard configuration (TP/PP degrees)
        shards: List of shard information
        tp_sharding_spec: Mapping of layer patterns to shard dimensions
        replicated_weights: List of layer patterns that are replicated
        model_config: Original model configuration
        total_size_bytes: Total size of all shards
    """

    model_id: str
    config: ShardConfig
    shards: list[ShardInfo] = field(default_factory=list)
    tp_sharding_spec: dict[str, str] = field(default_factory=dict)
    replicated_weights: list[str] = field(default_factory=list)
    model_config: dict[str, Any] = field(default_factory=dict)
    total_size_bytes: int = 0

    def __post_init__(self) -> None:
        """Compute derived fields."""
        if self.total_size_bytes == 0 and self.shards:
            self.total_size_bytes = sum(s.size_bytes for s in self.shards)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "model_id": self.model_id,
            "config": self.config.to_dict(),
            "shards": [s.to_dict() for s in self.shards],
            "tp_sharding_spec": self.tp_sharding_spec,
            "replicated_weights": self.replicated_weights,
            "model_config": self.model_config,
            "total_size_bytes": self.total_size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardManifest:
        """Deserialize from dict."""
        return cls(
            model_id=data["model_id"],
            config=ShardConfig.from_dict(data.get("config", {})),
            shards=[ShardInfo.from_dict(s) for s in data.get("shards", [])],
            tp_sharding_spec=data.get("tp_sharding_spec", {}),
            replicated_weights=data.get("replicated_weights", []),
            model_config=data.get("model_config", {}),
            total_size_bytes=data.get("total_size_bytes", 0),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> ShardManifest:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def save(self, path: Path) -> None:
        """Save manifest to file.

        Args:
            path: File path to save to
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: Path) -> ShardManifest:
        """Load manifest from file.

        Args:
            path: File path to load from

        Returns:
            ShardManifest instance
        """
        with path.open() as f:
            return cls.from_json(f.read())

    def get_shard_for_rank(self, pp_rank: int, tp_rank: int) -> ShardInfo | None:
        """Get shard info for a specific PP/TP rank.

        Args:
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank

        Returns:
            ShardInfo for the rank, or None if not found
        """
        for shard in self.shards:
            if shard.pp_rank == pp_rank and shard.tp_rank == tp_rank:
                return shard
        return None

    def get_shards_for_pp_rank(self, pp_rank: int) -> list[ShardInfo]:
        """Get all shards for a pipeline stage.

        Args:
            pp_rank: Pipeline parallel rank

        Returns:
            List of ShardInfo for all TP ranks in this PP stage
        """
        return [s for s in self.shards if s.pp_rank == pp_rank]

    def validate(self) -> list[str]:
        """Validate manifest consistency.

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check all PP/TP combinations exist
        expected_shards = self.config.pp_degree * self.config.tp_degree
        if len(self.shards) != expected_shards:
            errors.append(
                f"Expected {expected_shards} shards "
                f"(pp={self.config.pp_degree} * tp={self.config.tp_degree}), "
                f"got {len(self.shards)}"
            )

        # Check for duplicate ranks
        seen = set()
        for shard in self.shards:
            key = (shard.pp_rank, shard.tp_rank)
            if key in seen:
                errors.append(f"Duplicate shard for pp={shard.pp_rank}, tp={shard.tp_rank}")
            seen.add(key)

        # Check rank bounds
        for shard in self.shards:
            if shard.pp_rank < 0 or shard.pp_rank >= self.config.pp_degree:
                errors.append(
                    f"Invalid pp_rank {shard.pp_rank} for pp_degree {self.config.pp_degree}"
                )
            if shard.tp_rank < 0 or shard.tp_rank >= self.config.tp_degree:
                errors.append(
                    f"Invalid tp_rank {shard.tp_rank} for tp_degree {self.config.tp_degree}"
                )

        return errors


def compute_file_checksum(path: Path, algorithm: str = "sha256") -> str:
    """Compute checksum of a file.

    Args:
        path: Path to file
        algorithm: Hash algorithm to use

    Returns:
        Hex digest of file hash
    """
    hasher = hashlib.new(algorithm)
    with path.open("rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return f"{algorithm}:{hasher.hexdigest()}"


def create_shard_filename(pp_rank: int, tp_rank: int, extension: str = "safetensors") -> str:
    """Create standard shard filename.

    Args:
        pp_rank: Pipeline parallel rank
        tp_rank: Tensor parallel rank
        extension: File extension

    Returns:
        Filename in format "pp{N}_tp{M}.{ext}"
    """
    return f"pp{pp_rank}_tp{tp_rank}.{extension}"


def create_manifest_for_config(
    model_id: str,
    tp_degree: int,
    pp_degree: int,
    dtype: str = "float16",
) -> ShardManifest:
    """Create an empty manifest for a given configuration.

    Args:
        model_id: Model identifier
        tp_degree: Tensor parallel degree
        pp_degree: Pipeline parallel degree
        dtype: Weight data type

    Returns:
        ShardManifest with empty shards list
    """
    config = ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree, dtype=dtype)
    return ShardManifest(model_id=model_id, config=config)

