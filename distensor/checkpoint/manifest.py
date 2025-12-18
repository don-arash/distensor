"""Checkpoint manifest format and serialization.

Defines the structure of checkpoint metadata, including model info,
shard locations, and training state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from distensor.checkpoint.storage import CompressionType

MANIFEST_VERSION = "1.0"
MANIFEST_FILENAME = "manifest.json"


@dataclass
class ModelCheckpointInfo:
    """Information about the model in a checkpoint.

    Attributes:
        model_class: Name of the model class
        params_count: Total number of parameters
        pipeline_parallel: Pipeline parallelism degree
        tensor_parallel: Tensor parallelism degree
        data_parallel: Data parallelism degree
        model_config: Additional model configuration
    """

    model_class: str = ""
    params_count: int = 0
    pipeline_parallel: int = 1
    tensor_parallel: int = 1
    data_parallel: int = 1
    model_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "model_class": self.model_class,
            "params_count": self.params_count,
            "pipeline_parallel": self.pipeline_parallel,
            "tensor_parallel": self.tensor_parallel,
            "data_parallel": self.data_parallel,
            "model_config": self.model_config,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCheckpointInfo:
        """Deserialize from dict."""
        return cls(
            model_class=data.get("model_class", ""),
            params_count=data.get("params_count", 0),
            pipeline_parallel=data.get("pipeline_parallel", 1),
            tensor_parallel=data.get("tensor_parallel", 1),
            data_parallel=data.get("data_parallel", 1),
            model_config=data.get("model_config", {}),
        )


@dataclass
class ShardFileInfo:
    """Information about a checkpoint shard file.

    Attributes:
        filename: Name of the shard file
        size_bytes: File size in bytes
        checksum: SHA-256 checksum of file contents
        stage_id: Pipeline stage (PP rank)
        dp_rank: Data parallel rank
        tp_rank: Tensor parallel rank
        param_keys: Parameter names in this shard
        compression: Compression type used
    """

    filename: str
    size_bytes: int = 0
    checksum: str = ""
    stage_id: int = 0
    dp_rank: int = 0
    tp_rank: int = 0
    param_keys: list[str] = field(default_factory=list)
    compression: CompressionType = CompressionType.NONE

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "stage_id": self.stage_id,
            "dp_rank": self.dp_rank,
            "tp_rank": self.tp_rank,
            "param_keys": self.param_keys,
            "compression": self.compression.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardFileInfo:
        """Deserialize from dict."""
        compression_str = data.get("compression", "none")
        compression = CompressionType(compression_str)
        return cls(
            filename=data.get("filename", ""),
            size_bytes=data.get("size_bytes", 0),
            checksum=data.get("checksum", ""),
            stage_id=data.get("stage_id", 0),
            dp_rank=data.get("dp_rank", 0),
            tp_rank=data.get("tp_rank", 0),
            param_keys=data.get("param_keys", []),
            compression=compression,
        )


@dataclass
class TrainingState:
    """Training state for checkpoint resume.

    Attributes:
        step: Current training step
        epoch: Current epoch
        global_step: Global step across all epochs
        learning_rate: Current learning rate
        data_loader_state: DataLoader state dict for resume
    """

    step: int = 0
    epoch: int = 0
    global_step: int = 0
    learning_rate: float = 0.0
    data_loader_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "step": self.step,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "learning_rate": self.learning_rate,
            "data_loader_state": self.data_loader_state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingState:
        """Deserialize from dict."""
        return cls(
            step=data.get("step", 0),
            epoch=data.get("epoch", 0),
            global_step=data.get("global_step", 0),
            learning_rate=data.get("learning_rate", 0.0),
            data_loader_state=data.get("data_loader_state", {}),
        )


@dataclass
class CheckpointManifest:
    """Complete manifest for a distributed checkpoint.

    The manifest describes all files in a checkpoint and metadata needed
    to restore training state.

    Attributes:
        version: Manifest format version
        step: Training step when checkpoint was saved
        created_at: Timestamp when checkpoint was created
        model_info: Model configuration and parallelism info
        shard_files: List of model shard files
        optimizer_state_files: List of optimizer state files
        training_state: Training loop state (step, epoch, LR, data position)
        metadata: User-provided extra metadata
    """

    version: str = MANIFEST_VERSION
    step: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    model_info: ModelCheckpointInfo = field(default_factory=ModelCheckpointInfo)
    shard_files: list[ShardFileInfo] = field(default_factory=list)
    optimizer_state_files: list[ShardFileInfo] = field(default_factory=list)
    training_state: TrainingState = field(default_factory=TrainingState)
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "version": self.version,
            "step": self.step,
            "created_at": self.created_at.isoformat(),
            "model_info": self.model_info.to_dict(),
            "shard_files": [s.to_dict() for s in self.shard_files],
            "optimizer_state_files": [s.to_dict() for s in self.optimizer_state_files],
            "training_state": self.training_state.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointManifest:
        """Deserialize from dict."""
        created_at_str = data.get("created_at", "")
        created_at = (
            datetime.fromisoformat(created_at_str) if created_at_str else datetime.now()
        )

        return cls(
            version=data.get("version", MANIFEST_VERSION),
            step=data.get("step", 0),
            created_at=created_at,
            model_info=ModelCheckpointInfo.from_dict(data.get("model_info", {})),
            shard_files=[
                ShardFileInfo.from_dict(s) for s in data.get("shard_files", [])
            ],
            optimizer_state_files=[
                ShardFileInfo.from_dict(s) for s in data.get("optimizer_state_files", [])
            ],
            training_state=TrainingState.from_dict(data.get("training_state", {})),
            metadata=data.get("metadata", {}),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> CheckpointManifest:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def total_size_bytes(self) -> int:
        """Calculate total size of all shard files."""
        return sum(s.size_bytes for s in self.shard_files) + sum(
            s.size_bytes for s in self.optimizer_state_files
        )

    def num_shards(self) -> int:
        """Get total number of shard files."""
        return len(self.shard_files) + len(self.optimizer_state_files)

    def has_optimizer_state(self) -> bool:
        """Check if checkpoint includes optimizer state."""
        return len(self.optimizer_state_files) > 0


def compute_checksum(data: bytes) -> str:
    """Compute SHA-256 checksum for data.

    Args:
        data: Bytes to checksum

    Returns:
        Hex-encoded SHA-256 hash with sha256: prefix
    """
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def verify_checksum(data: bytes, checksum: str) -> bool:
    """Verify data matches expected checksum.

    Args:
        data: Bytes to verify
        checksum: Expected checksum (sha256:... format)

    Returns:
        True if checksum matches
    """
    expected = compute_checksum(data)
    return expected == checksum


def create_shard_filename(
    prefix: str,
    stage_id: int,
    tp_rank: int,
    dp_rank: int = 0,
    extension: str = ".safetensors",
) -> str:
    """Create a standard shard filename.

    Args:
        prefix: Filename prefix (e.g., "model" or "optimizer")
        stage_id: Pipeline stage (PP rank)
        tp_rank: Tensor parallel rank
        dp_rank: Data parallel rank (usually 0 for DP-replicated state)
        extension: File extension

    Returns:
        Filename in format: {prefix}_pp{stage}_tp{tp}_dp{dp}{ext}
    """
    if dp_rank > 0:
        return f"{prefix}_pp{stage_id}_tp{tp_rank}_dp{dp_rank}{extension}"
    return f"{prefix}_pp{stage_id}_tp{tp_rank}{extension}"


def parse_shard_filename(filename: str) -> dict[str, int]:
    """Parse shard filename to extract rank info.

    Args:
        filename: Shard filename

    Returns:
        Dict with pp_rank, tp_rank, dp_rank (if present)
    """
    import re

    result = {"pp_rank": 0, "tp_rank": 0, "dp_rank": 0}

    # Match patterns like pp0_tp1 or pp0_tp1_dp2
    pp_match = re.search(r"pp(\d+)", filename)
    if pp_match:
        result["pp_rank"] = int(pp_match.group(1))

    tp_match = re.search(r"tp(\d+)", filename)
    if tp_match:
        result["tp_rank"] = int(tp_match.group(1))

    dp_match = re.search(r"dp(\d+)", filename)
    if dp_match:
        result["dp_rank"] = int(dp_match.group(1))

    return result

