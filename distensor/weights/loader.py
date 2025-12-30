"""Weight loading coordination for distributed models.

Provides utilities to load weight shards from various sources and apply
them to model parameters with proper TP/PP partitioning.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from distensor.nn.sharding.apply import apply_tp_spec_to_state_dict, shard_tensor_for_tp_rank
from distensor.nn.sharding.presets import build_tp_spec
from distensor.nn.sharding.tensor_spec import Shard
from distensor.weights.manifest import ShardConfig, ShardInfo, ShardManifest

if TYPE_CHECKING:
    from distensor.weights.sources import WeightsSource

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """Result from loading weight shards.

    Attributes:
        loaded_params: Number of parameters loaded
        total_bytes: Total bytes loaded
        skipped_params: Number of parameters skipped
        errors: List of error messages
        load_time_seconds: Time taken to load
    """

    loaded_params: int = 0
    total_bytes: int = 0
    skipped_params: int = 0
    errors: list[str] = field(default_factory=list)
    load_time_seconds: float = 0.0

    @property
    def success(self) -> bool:
        """Check if load was successful."""
        return len(self.errors) == 0


class WeightLoader:
    """Coordinates loading of weight shards for a worker.

    Handles downloading shards from sources, applying TP sharding,
    and loading into model parameters.
    """

    def __init__(
        self,
        source: WeightsSource,
        pp_rank: int,
        tp_rank: int,
        pp_degree: int,
        tp_degree: int,
        model_type: str = "llama",
    ) -> None:
        """Initialize weight loader.

        Args:
            source: Weights source to load from
            pp_rank: Pipeline parallel rank for this worker
            tp_rank: Tensor parallel rank for this worker
            pp_degree: Total pipeline parallel degree
            tp_degree: Total tensor parallel degree
            model_type: Model architecture type for sharding rules
        """
        self._source = source
        self._pp_rank = pp_rank
        self._tp_rank = tp_rank
        self._pp_degree = pp_degree
        self._tp_degree = tp_degree
        self._model_type = model_type
        self._config = ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree)
        self._tp_spec = build_tp_spec(model_type)

    def load_into_model(
        self,
        model: torch.nn.Module,
        strict: bool = True,
        device: str | torch.device = "cpu",
    ) -> LoadResult:
        """Load weights into a model.

        Args:
            model: PyTorch model to load weights into
            strict: Whether to require all parameters match
            device: Target device for loaded weights

        Returns:
            LoadResult with load statistics
        """
        import time

        start_time = time.time()
        result = LoadResult()

        # Get shard URL for this rank
        shard_url = self._source.get_shard_url(
            self._pp_rank,
            self._tp_rank,
            self._config,
        )

        try:
            # Load tensor data from shard
            tensors = self._load_shard_tensors(shard_url, device)
        except Exception as e:
            result.errors.append(f"Failed to load shard: {e}")
            result.load_time_seconds = time.time() - start_time
            return result

        # Apply TP sharding if needed using canonical spec
        if self._tp_degree > 1:
            tensors = apply_tp_spec_to_state_dict(
                tensors, self._tp_spec, tp_rank=self._tp_rank, tp_degree=self._tp_degree
            )

        # Get model state dict keys
        model_state = model.state_dict()

        # Apply loaded tensors to model
        for name, param in model_state.items():
            tensor = tensors.get(name)
            if tensor is None:
                if strict:
                    result.errors.append(f"Missing parameter: {name}")
                result.skipped_params += 1
                continue

            # Verify shape matches
            if tensor.shape != param.shape:
                result.errors.append(
                    f"Shape mismatch for {name}: expected {param.shape}, got {tensor.shape}"
                )
                result.skipped_params += 1
                continue

            # Load into model
            with torch.no_grad():
                param.copy_(tensor)

            result.loaded_params += 1
            result.total_bytes += tensor.numel() * tensor.element_size()

        result.load_time_seconds = time.time() - start_time
        return result

    def _load_shard_tensors(
        self,
        shard_url: str,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from a shard file.

        Args:
            shard_url: URL or path to shard
            device: Target device

        Returns:
            Dict mapping tensor names to tensors
        """
        # Handle different URL schemes
        if shard_url.startswith("s3://"):
            return self._load_from_s3(shard_url, device)
        if shard_url.startswith("gs://"):
            return self._load_from_gcs(shard_url, device)
        if shard_url.startswith(("http://", "https://")):
            return self._load_from_url(shard_url, device)
        # Local file
        return self._load_from_local(Path(shard_url), device)

    def _load_from_local(
        self,
        path: Path,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from local file."""
        if path.suffix == ".safetensors":
            return self._load_safetensors(path, device)
        # Assume PyTorch format
        return torch.load(path, map_location=device, weights_only=True)

    def _load_safetensors(
        self,
        path: Path,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from safetensors file."""
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ImportError(
                "safetensors is required for loading .safetensors files. "
                "Install with: pip install safetensors"
            ) from e

        return load_file(str(path), device=str(device))

    def _load_from_s3(
        self,
        url: str,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from S3."""
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "boto3 is required for S3 loading. Install with: pip install boto3"
            ) from e

        import tempfile

        # Parse S3 URL
        parts = url.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        # Get credentials from source
        creds = self._source.get_credentials() or {}
        session = boto3.Session(
            profile_name=creds.get("aws_profile"),
            region_name=creds.get("aws_region"),
        )
        s3 = session.client("s3")

        # Download to temp file
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            s3.download_fileobj(bucket, key, f)
            temp_path = Path(f.name)

        try:
            return self._load_from_local(temp_path, device)
        finally:
            temp_path.unlink()

    def _load_from_gcs(
        self,
        url: str,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from GCS."""
        try:
            from google.cloud import storage  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "google-cloud-storage is required for GCS loading. "
                "Install with: pip install google-cloud-storage"
            ) from e

        import tempfile

        # Parse GCS URL
        parts = url.replace("gs://", "").split("/", 1)
        bucket_name = parts[0]
        blob_name = parts[1] if len(parts) > 1 else ""

        # Get credentials
        creds = self._source.get_credentials() or {}
        client = storage.Client(project=creds.get("gcp_project"))
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        # Download to temp file
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            blob.download_to_filename(f.name)
            temp_path = Path(f.name)

        try:
            return self._load_from_local(temp_path, device)
        finally:
            temp_path.unlink()

    def _load_from_url(
        self,
        url: str,
        device: str | torch.device,
    ) -> dict[str, torch.Tensor]:
        """Load tensors from HTTP URL."""
        import tempfile
        import urllib.request

        # Add auth header if available
        creds = self._source.get_credentials() or {}
        headers = {}
        if "hf_token" in creds:
            headers["Authorization"] = f"Bearer {creds['hf_token']}"

        request = urllib.request.Request(url, headers=headers)

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            with urllib.request.urlopen(request) as response:
                f.write(response.read())
            temp_path = Path(f.name)

        try:
            return self._load_from_local(temp_path, device)
        finally:
            temp_path.unlink()


def _get_layers_for_stage(num_layers: int, pp_degree: int, pp_rank: int) -> tuple[int, int]:
    """Uniform layer partitioning across PP ranks."""
    layers_per_stage = num_layers // pp_degree
    remainder = num_layers % pp_degree
    if pp_rank < remainder:
        start = pp_rank * (layers_per_stage + 1)
        end = start + layers_per_stage + 1
    else:
        start = pp_rank * layers_per_stage + remainder
        end = start + layers_per_stage
    return start, end


def _get_layer_pp_assignment(layer_name: str, num_layers: int, pp_degree: int) -> int:
    """Assign a parameter to a PP stage based on layer index heuristics."""
    match = re.search(r"layers?\\.(\\d+)\\.", layer_name)
    if not match:
        if "embed" in layer_name.lower():
            return 0
        if ("lm_head" in layer_name.lower()) or layer_name.endswith(".norm.weight"):
            return pp_degree - 1
        return 0
    layer_idx = int(match.group(1))
    for pp_rank in range(pp_degree):
        start, end = _get_layers_for_stage(num_layers, pp_degree, pp_rank)
        if start <= layer_idx < end:
            return pp_rank
    return 0


def load_sharded_model(
    model: torch.nn.Module,
    source: WeightsSource,
    pp_rank: int,
    tp_rank: int,
    pp_degree: int,
    tp_degree: int,
    model_type: str = "llama",
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> LoadResult:
    """Load sharded weights into a model.

    Convenience function that creates a WeightLoader and loads weights.

    Args:
        model: PyTorch model to load weights into
        source: Weights source
        pp_rank: Pipeline parallel rank
        tp_rank: Tensor parallel rank
        pp_degree: Pipeline parallel degree
        tp_degree: Tensor parallel degree
        model_type: Model architecture type
        device: Target device
        strict: Whether to require all parameters

    Returns:
        LoadResult with statistics
    """
    loader = WeightLoader(
        source=source,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        pp_degree=pp_degree,
        tp_degree=tp_degree,
        model_type=model_type,
    )
    return loader.load_into_model(model, strict=strict, device=device)


def create_shard_files(
    source_path: Path,
    output_dir: Path,
    tp_degree: int,
    pp_degree: int,
    num_layers: int,
    model_type: str = "llama",
) -> ShardManifest:
    """Create pre-sharded weight files from a single model.

    Reads full model weights and creates separate files for each PP/TP
    combination.

    Args:
        source_path: Path to source weights (safetensors or pytorch)
        output_dir: Directory to write shards
        tp_degree: Tensor parallel degree
        pp_degree: Pipeline parallel degree
        num_layers: Number of transformer layers in model
        model_type: Model architecture type

    Returns:
        ShardManifest describing created shards
    """
    try:
        from safetensors.torch import load_file, save_file
    except ImportError as e:
        raise ImportError("safetensors is required. Install with: pip install safetensors") from e

    from distensor.weights.manifest import (
        ShardConfig,
        ShardManifest,
        compute_file_checksum,
        create_shard_filename,
    )

    # Load source weights
    if source_path.suffix == ".safetensors":
        full_weights = load_file(str(source_path))
    else:
        full_weights = torch.load(source_path, map_location="cpu", weights_only=True)

    tp_spec = build_tp_spec(model_type)

    output_dir.mkdir(parents=True, exist_ok=True)
    shards = []

    for pp_rank in range(pp_degree):
        for tp_rank in range(tp_degree):
            shard_tensors: dict[str, torch.Tensor] = {}
            layers_in_shard: list[str] = []

            for name, tensor in full_weights.items():
                # Check if this parameter belongs to this PP stage
                assigned_pp = _get_layer_pp_assignment(name, num_layers, pp_degree)
                if assigned_pp != pp_rank:
                    continue

                # Apply TP sharding
                if tp_degree > 1:
                    spec = tp_spec.get_spec_for_param(name)
                    if isinstance(spec, Shard):
                        tensor = shard_tensor_for_tp_rank(
                            tensor,
                            shard_dim=spec.dim,
                            tp_rank=tp_rank,
                            tp_degree=tp_degree,
                        )

                shard_tensors[name] = tensor
                layers_in_shard.append(name)

            # Save shard
            filename = create_shard_filename(pp_rank, tp_rank)
            shard_path = output_dir / filename
            save_file(shard_tensors, str(shard_path))

            # Create shard info
            size_bytes = shard_path.stat().st_size
            checksum = compute_file_checksum(shard_path)

            shards.append(
                ShardInfo(
                    file=filename,
                    pp_rank=pp_rank,
                    tp_rank=tp_rank,
                    layers=layers_in_shard,
                    size_bytes=size_bytes,
                    checksum=checksum,
                    tensor_count=len(shard_tensors),
                )
            )

            logger.info(
                f"Created shard pp{pp_rank}_tp{tp_rank}: "
                f"{len(shard_tensors)} tensors, {size_bytes / 1e6:.1f} MB"
            )

    # Create manifest
    config = ShardConfig(tp_degree=tp_degree, pp_degree=pp_degree)
    manifest = ShardManifest(
        model_id=source_path.stem,
        config=config,
        shards=shards,
    )

    # Save manifest
    manifest.save(output_dir / "manifest.json")

    return manifest
