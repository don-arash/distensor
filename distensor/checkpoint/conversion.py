"""Checkpoint format conversion utilities.

Provides conversion between disTensor sharded format and standard formats
like HuggingFace safetensors for inference export.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import torch

from distensor.checkpoint.manifest import (
    CheckpointManifest,
    ShardFileInfo,
    compute_checksum,
)
from distensor.checkpoint.storage import (
    LocalStorage,
    decompress_data,
)
from distensor.core.exceptions import CheckpointError

logger = logging.getLogger(__name__)


def convert_to_huggingface(
    checkpoint_path: str,
    output_path: str,
    model_config: dict[str, Any] | None = None,
) -> None:
    """Convert disTensor checkpoint to HuggingFace format.

    Merges all shards into a single model file compatible with HuggingFace
    Transformers library for inference.

    Args:
        checkpoint_path: Path to disTensor checkpoint directory
        output_path: Path to output HuggingFace-format directory
        model_config: Optional model config to include

    Raises:
        CheckpointError: If conversion fails
        ImportError: If safetensors is not installed
    """
    try:
        from safetensors.torch import save_file as save_safetensors
    except ImportError as e:
        raise ImportError(
            "safetensors is required for HuggingFace conversion. "
            "Install with: pip install safetensors"
        ) from e

    # Read checkpoint manifest
    storage = LocalStorage(Path(checkpoint_path))
    try:
        manifest_data = storage.read("manifest.json")
        manifest = CheckpointManifest.from_json(manifest_data.decode("utf-8"))
    except Exception as e:
        raise CheckpointError(
            f"Failed to read manifest from {checkpoint_path}",
            {"error": str(e)},
        ) from e

    # Merge all model shards
    merged_state: dict[str, torch.Tensor] = {}

    for shard_info in manifest.shard_files:
        shard_path = f"model/{shard_info.filename}"
        try:
            data = storage.read(shard_path)
            data = decompress_data(data, shard_info.compression)

            buffer = io.BytesIO(data)
            state_dict = torch.load(buffer, weights_only=False)

            merged_state.update(state_dict)
        except Exception as e:
            logger.warning(f"Failed to load shard {shard_path}: {e}")

    if not merged_state:
        raise CheckpointError(
            "No model weights found in checkpoint",
            {"checkpoint_path": checkpoint_path},
        )

    # Create output directory
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as safetensors
    output_file = output_dir / "model.safetensors"
    save_safetensors(merged_state, str(output_file))

    # Save config if provided
    if model_config:
        config_file = output_dir / "config.json"
        config_file.write_text(json.dumps(model_config, indent=2))

    logger.info(
        f"Converted checkpoint to HuggingFace format at {output_path} "
        f"({len(merged_state)} tensors)"
    )


def convert_from_huggingface(
    hf_path: str,
    output_path: str,
    pipeline_parallel: int = 1,
    tensor_parallel: int = 1,
) -> CheckpointManifest:
    """Convert HuggingFace checkpoint to disTensor sharded format.

    Splits the model weights according to the specified parallelism
    configuration.

    Args:
        hf_path: Path to HuggingFace model directory
        output_path: Path to output disTensor checkpoint directory
        pipeline_parallel: Number of pipeline stages
        tensor_parallel: Tensor parallel degree

    Returns:
        CheckpointManifest for the converted checkpoint

    Raises:
        CheckpointError: If conversion fails
    """
    try:
        from safetensors.torch import load_file as load_safetensors
    except ImportError:
        # Fall back to torch loading
        load_safetensors = None

    hf_dir = Path(hf_path)

    # Load model weights
    state_dict: dict[str, torch.Tensor] = {}

    safetensors_file = hf_dir / "model.safetensors"
    pytorch_file = hf_dir / "pytorch_model.bin"

    if safetensors_file.exists() and load_safetensors:
        state_dict = load_safetensors(str(safetensors_file))
    elif pytorch_file.exists():
        state_dict = torch.load(pytorch_file, weights_only=False)
    else:
        # Try to find any safetensors files
        safetensors_files = list(hf_dir.glob("*.safetensors"))
        if safetensors_files and load_safetensors:
            for sf in safetensors_files:
                state_dict.update(load_safetensors(str(sf)))
        else:
            raise CheckpointError(
                f"No model weights found in {hf_path}",
                {"path": hf_path},
            )

    # Create output directory
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model").mkdir(exist_ok=True)

    # For now, just create a single shard (full sharding would require
    # layer analysis which is model-specific)
    from distensor.checkpoint.manifest import (
        CheckpointManifest,
        ModelCheckpointInfo,
        ShardFileInfo,
        TrainingState,
        create_shard_filename,
    )

    shard_files: list[ShardFileInfo] = []

    for pp_rank in range(pipeline_parallel):
        for tp_rank in range(tensor_parallel):
            filename = create_shard_filename("model", pp_rank, tp_rank, extension=".pt")
            shard_path = output_dir / "model" / filename

            # For single shard, save all weights to pp0_tp0
            shard_data = state_dict if pp_rank == 0 and tp_rank == 0 else {}

            # Serialize
            buffer = io.BytesIO()
            torch.save(shard_data, buffer)
            data = buffer.getvalue()

            # Write
            shard_path.write_bytes(data)

            shard_files.append(
                ShardFileInfo(
                    filename=filename,
                    size_bytes=len(data),
                    checksum=compute_checksum(data),
                    stage_id=pp_rank,
                    tp_rank=tp_rank,
                    param_keys=list(shard_data.keys()),
                )
            )

    # Build manifest
    manifest = CheckpointManifest(
        step=0,
        model_info=ModelCheckpointInfo(
            params_count=sum(p.numel() for p in state_dict.values()),
            pipeline_parallel=pipeline_parallel,
            tensor_parallel=tensor_parallel,
        ),
        shard_files=shard_files,
        training_state=TrainingState(),
        metadata={"source": "huggingface", "source_path": hf_path},
    )

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json())

    logger.info(
        f"Converted HuggingFace model to disTensor format at {output_path} "
        f"(PP={pipeline_parallel}, TP={tensor_parallel})"
    )

    return manifest


def merge_shards(
    checkpoint_path: str,
    output_file: str,
    include_optimizer: bool = False,
) -> dict[str, Any]:
    """Merge all shards from a checkpoint into a single state dict.

    Useful for exporting a complete model or for analysis.

    Args:
        checkpoint_path: Path to checkpoint directory
        output_file: Path to output .pt file
        include_optimizer: Whether to include optimizer state

    Returns:
        Merged state dict
    """
    storage = LocalStorage(Path(checkpoint_path))

    # Read manifest
    manifest_data = storage.read("manifest.json")
    manifest = CheckpointManifest.from_json(manifest_data.decode("utf-8"))

    # Merge model shards
    model_state: dict[str, Any] = {}
    for shard_info in manifest.shard_files:
        shard_path = f"model/{shard_info.filename}"
        try:
            data = storage.read(shard_path)
            data = decompress_data(data, shard_info.compression)
            buffer = io.BytesIO(data)
            state_dict = torch.load(buffer, weights_only=False)
            model_state.update(state_dict)
        except Exception as e:
            logger.warning(f"Failed to load shard {shard_path}: {e}")

    result: dict[str, Any] = {"model_state_dict": model_state}

    # Optionally merge optimizer shards
    if include_optimizer and manifest.optimizer_state_files:
        optimizer_state: dict[str, Any] = {}
        for shard_info in manifest.optimizer_state_files:
            shard_path = f"optimizer/{shard_info.filename}"
            try:
                data = storage.read(shard_path)
                data = decompress_data(data, shard_info.compression)
                buffer = io.BytesIO(data)
                state_dict = torch.load(buffer, weights_only=False)
                optimizer_state.update(state_dict)
            except Exception as e:
                logger.warning(f"Failed to load optimizer shard {shard_path}: {e}")

        result["optimizer_state_dict"] = optimizer_state

    # Add metadata
    result["step"] = manifest.step
    result["training_state"] = manifest.training_state.to_dict()

    # Save merged file
    torch.save(result, output_file)

    logger.info(
        f"Merged {len(manifest.shard_files)} shards to {output_file} "
        f"({len(model_state)} model keys)"
    )

    return result


def split_checkpoint(
    merged_file: str,
    output_path: str,
    pipeline_parallel: int = 1,
    tensor_parallel: int = 1,
) -> CheckpointManifest:
    """Split a merged checkpoint into shards.

    Creates a disTensor checkpoint from a single PyTorch state dict file.

    Args:
        merged_file: Path to merged .pt file
        output_path: Output checkpoint directory
        pipeline_parallel: Pipeline parallelism degree
        tensor_parallel: Tensor parallelism degree

    Returns:
        CheckpointManifest for the split checkpoint
    """
    # Load merged state
    merged = torch.load(merged_file, weights_only=False)

    model_state = merged.get("model_state_dict", merged)
    optimizer_state = merged.get("optimizer_state_dict", {})
    step = merged.get("step", 0)

    # Create output directory
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model").mkdir(exist_ok=True)
    if optimizer_state:
        (output_dir / "optimizer").mkdir(exist_ok=True)

    from distensor.checkpoint.manifest import (
        CheckpointManifest,
        ModelCheckpointInfo,
        ShardFileInfo,
        TrainingState,
        create_shard_filename,
    )

    shard_files: list[ShardFileInfo] = []
    optimizer_files: list[ShardFileInfo] = []

    # Create model shards
    for pp_rank in range(pipeline_parallel):
        for tp_rank in range(tensor_parallel):
            filename = create_shard_filename("model", pp_rank, tp_rank, extension=".pt")
            shard_path = output_dir / "model" / filename

            # Put all weights in first shard
            shard_data = model_state if (pp_rank == 0 and tp_rank == 0) else {}

            buffer = io.BytesIO()
            torch.save(shard_data, buffer)
            data = buffer.getvalue()
            shard_path.write_bytes(data)

            shard_files.append(
                ShardFileInfo(
                    filename=filename,
                    size_bytes=len(data),
                    checksum=compute_checksum(data),
                    stage_id=pp_rank,
                    tp_rank=tp_rank,
                    param_keys=list(shard_data.keys()),
                )
            )

    # Create optimizer shards if present
    if optimizer_state:
        for pp_rank in range(pipeline_parallel):
            for tp_rank in range(tensor_parallel):
                filename = create_shard_filename(
                    "optimizer", pp_rank, tp_rank, extension=".pt"
                )
                shard_path = output_dir / "optimizer" / filename

                shard_data = (
                    optimizer_state if (pp_rank == 0 and tp_rank == 0) else {}
                )

                buffer = io.BytesIO()
                torch.save(shard_data, buffer)
                data = buffer.getvalue()
                shard_path.write_bytes(data)

                optimizer_files.append(
                    ShardFileInfo(
                        filename=filename,
                        size_bytes=len(data),
                        checksum=compute_checksum(data),
                        stage_id=pp_rank,
                        tp_rank=tp_rank,
                    )
                )

    # Build manifest
    training_state_dict = merged.get("training_state", {})

    manifest = CheckpointManifest(
        step=step,
        model_info=ModelCheckpointInfo(
            params_count=sum(p.numel() for p in model_state.values()),
            pipeline_parallel=pipeline_parallel,
            tensor_parallel=tensor_parallel,
        ),
        shard_files=shard_files,
        optimizer_state_files=optimizer_files,
        training_state=TrainingState.from_dict(training_state_dict),
    )

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json())

    logger.info(
        f"Split checkpoint into {len(shard_files)} model shards at {output_path}"
    )

    return manifest

