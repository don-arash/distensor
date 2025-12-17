"""Weight source abstractions for distributed model loading.

Provides abstract base class and concrete implementations for loading model
weights from various backends (HuggingFace, S3, GCS, local, disTensor cache).
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from distensor.weights.manifest import ShardConfig


@dataclass
class WeightsSource(ABC):
    """Abstract base class for weight sources.

    WeightsSource defines the interface for loading model weights from various
    backends. Implementations handle different storage systems (HuggingFace Hub,
    S3, GCS, local filesystem, disTensor cache).

    Workers use the source to download only their assigned shards based on
    PP/TP rank, enabling efficient loading of 70B+ models.
    """

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Get model configuration (architecture metadata).

        Returns:
            Dict containing model configuration like hidden_size, num_layers, etc.
        """

    @abstractmethod
    def get_shard_url(
        self,
        pp_rank: int,
        tp_rank: int,
        config: ShardConfig,
    ) -> str:
        """Get URL/path for a specific shard.

        Args:
            pp_rank: Pipeline parallel rank (stage index)
            tp_rank: Tensor parallel rank
            config: Shard configuration with TP/PP degrees

        Returns:
            URL or path to the shard file
        """

    @abstractmethod
    def supports_pre_sharding(self) -> bool:
        """Check if source has pre-computed shards.

        Pre-sharded sources have weights already split for specific TP/PP
        configurations, avoiding on-the-fly sharding.

        Returns:
            True if source has pre-sharded weights
        """

    @abstractmethod
    def get_credentials(self) -> dict[str, str] | None:
        """Get credentials for worker authentication.

        Returns:
            Dict of credential key-value pairs, or None if no auth needed
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict.

        Returns:
            Dict representation (credentials masked)
        """

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightsSource:
        """Deserialize from dict.

        Args:
            data: Dict with source_type and source-specific fields

        Returns:
            WeightsSource instance

        Raises:
            ValueError: If source_type is unknown
        """
        source_type = data.get("source_type")
        if source_type == "huggingface":
            return HuggingFaceSource(
                model_id=data["model_id"],
                revision=data.get("revision"),
                token=data.get("token"),
            )
        if source_type == "s3":
            return S3Source(
                bucket=data["bucket"],
                prefix=data["prefix"],
                region=data.get("region"),
                profile=data.get("profile"),
            )
        if source_type == "gcs":
            return GCSSource(
                bucket=data["bucket"],
                prefix=data["prefix"],
                project=data.get("project"),
            )
        if source_type == "local":
            return LocalSource(path=Path(data["path"]))
        if source_type == "distensor":
            return DisTensorSource(
                model_id=data["model_id"],
                cache_url=data.get("cache_url"),
            )
        raise ValueError(f"Unknown source_type: {source_type}")


@dataclass
class HuggingFaceSource(WeightsSource):
    """HuggingFace Hub weights source.

    Loads weights from HuggingFace model hub. Supports gated models with
    authentication tokens.

    Attributes:
        model_id: HuggingFace model identifier (e.g., "meta-llama/Llama-3-70B")
        revision: Git revision (branch, tag, or commit hash)
        token: Authentication token for gated models
    """

    model_id: str
    revision: str | None = None
    token: str | None = None
    _config_cache: dict[str, Any] | None = field(default=None, repr=False)

    def get_config(self) -> dict[str, Any]:
        """Get model config from HuggingFace Hub.

        Returns:
            Model configuration dict

        Raises:
            ImportError: If huggingface_hub is not installed
        """
        if self._config_cache is not None:
            return self._config_cache

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "huggingface_hub is required for HuggingFaceSource. "
                "Install with: pip install huggingface_hub"
            ) from e

        config_path = hf_hub_download(
            repo_id=self.model_id,
            filename="config.json",
            revision=self.revision,
            token=self.token,
        )
        with Path(config_path).open() as f:
            config = json.load(f)
        # Cache for future calls
        object.__setattr__(self, "_config_cache", config)
        return config

    def get_shard_url(
        self,
        _pp_rank: int,
        _tp_rank: int,
        _config: ShardConfig,
    ) -> str:
        """Get HuggingFace Hub URL for shard download.

        For non-pre-sharded models, returns the base model files URL.
        Workers will shard on-the-fly based on their rank.

        Args:
            _pp_rank: Pipeline parallel rank (unused, HF models not pre-sharded)
            _tp_rank: Tensor parallel rank (unused, HF models not pre-sharded)
            _config: Shard configuration (unused, HF models not pre-sharded)

        Returns:
            HuggingFace Hub URL pattern
        """
        base_url = f"https://huggingface.co/{self.model_id}/resolve/"
        revision = self.revision or "main"
        # Standard safetensors pattern
        return f"{base_url}{revision}/model.safetensors"

    def supports_pre_sharding(self) -> bool:
        """HuggingFace models are not pre-sharded by default."""
        return False

    def get_credentials(self) -> dict[str, str] | None:
        """Get HuggingFace token if provided."""
        if self.token:
            return {"hf_token": self.token}
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict (token masked)."""
        return {
            "source_type": "huggingface",
            "model_id": self.model_id,
            "revision": self.revision,
            "has_token": self.token is not None,
        }


@dataclass
class S3Source(WeightsSource):
    """AWS S3 weights source.

    Loads weights from an S3 bucket. Supports pre-sharded models stored
    with a specific naming convention.

    Attributes:
        bucket: S3 bucket name
        prefix: Key prefix (path within bucket)
        region: AWS region
        profile: AWS profile name for credentials
    """

    bucket: str
    prefix: str
    region: str | None = None
    profile: str | None = None
    _config_cache: dict[str, Any] | None = field(default=None, repr=False)

    def get_config(self) -> dict[str, Any]:
        """Get model config from S3.

        Returns:
            Model configuration dict

        Raises:
            ImportError: If boto3 is not installed
        """
        if self._config_cache is not None:
            return self._config_cache

        try:
            import boto3
        except ImportError as e:
            raise ImportError(
                "boto3 is required for S3Source. Install with: pip install boto3"
            ) from e

        session = boto3.Session(profile_name=self.profile, region_name=self.region)
        s3 = session.client("s3")

        config_key = f"{self.prefix}/config.json".lstrip("/")
        response = s3.get_object(Bucket=self.bucket, Key=config_key)
        config = json.loads(response["Body"].read().decode("utf-8"))

        object.__setattr__(self, "_config_cache", config)
        return config

    def get_shard_url(
        self,
        pp_rank: int,
        tp_rank: int,
        _config: ShardConfig,
    ) -> str:
        """Get S3 URL for shard.

        Args:
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            _config: Shard configuration (unused, S3 path is fixed)

        Returns:
            S3 URL for the shard file
        """
        shard_name = f"pp{pp_rank}_tp{tp_rank}.safetensors"
        key = f"{self.prefix}/{shard_name}".lstrip("/")
        return f"s3://{self.bucket}/{key}"

    def supports_pre_sharding(self) -> bool:
        """S3 sources can have pre-sharded weights."""
        return True

    def get_credentials(self) -> dict[str, str] | None:
        """Get AWS credentials."""
        creds = {}
        if self.profile:
            creds["aws_profile"] = self.profile
        if self.region:
            creds["aws_region"] = self.region
        # Also check environment
        if os.environ.get("AWS_ACCESS_KEY_ID"):
            creds["aws_access_key_id"] = os.environ["AWS_ACCESS_KEY_ID"]
        if os.environ.get("AWS_SECRET_ACCESS_KEY"):
            creds["aws_secret_access_key"] = os.environ["AWS_SECRET_ACCESS_KEY"]
        return creds or None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "source_type": "s3",
            "bucket": self.bucket,
            "prefix": self.prefix,
            "region": self.region,
            "profile": self.profile,
        }


@dataclass
class GCSSource(WeightsSource):
    """Google Cloud Storage weights source.

    Loads weights from a GCS bucket. Supports pre-sharded models.

    Attributes:
        bucket: GCS bucket name
        prefix: Blob prefix (path within bucket)
        project: GCP project ID
    """

    bucket: str
    prefix: str
    project: str | None = None
    _config_cache: dict[str, Any] | None = field(default=None, repr=False)

    def get_config(self) -> dict[str, Any]:
        """Get model config from GCS.

        Returns:
            Model configuration dict

        Raises:
            ImportError: If google-cloud-storage is not installed
        """
        if self._config_cache is not None:
            return self._config_cache

        try:
            from google.cloud import storage
        except ImportError as e:
            raise ImportError(
                "google-cloud-storage is required for GCSSource. "
                "Install with: pip install google-cloud-storage"
            ) from e

        client = storage.Client(project=self.project)
        bucket = client.bucket(self.bucket)

        config_blob = bucket.blob(f"{self.prefix}/config.json".lstrip("/"))
        config = json.loads(config_blob.download_as_text())

        object.__setattr__(self, "_config_cache", config)
        return config

    def get_shard_url(
        self,
        pp_rank: int,
        tp_rank: int,
        _config: ShardConfig,
    ) -> str:
        """Get GCS URL for shard.

        Args:
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            _config: Shard configuration (unused, GCS path is fixed)

        Returns:
            GCS URL for the shard file
        """
        shard_name = f"pp{pp_rank}_tp{tp_rank}.safetensors"
        path = f"{self.prefix}/{shard_name}".lstrip("/")
        return f"gs://{self.bucket}/{path}"

    def supports_pre_sharding(self) -> bool:
        """GCS sources can have pre-sharded weights."""
        return True

    def get_credentials(self) -> dict[str, str] | None:
        """Get GCS credentials."""
        creds = {}
        if self.project:
            creds["gcp_project"] = self.project
        # Check for service account key file
        if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            creds["gcp_credentials_file"] = os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
        return creds or None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "source_type": "gcs",
            "bucket": self.bucket,
            "prefix": self.prefix,
            "project": self.project,
        }


@dataclass
class LocalSource(WeightsSource):
    """Local filesystem weights source.

    Loads weights from local directory. Useful for testing and when weights
    are already downloaded.

    Attributes:
        path: Path to weights directory
    """

    path: Path
    _config_cache: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Convert string path to Path object."""
        if isinstance(self.path, str):
            object.__setattr__(self, "path", Path(self.path))

    def get_config(self) -> dict[str, Any]:
        """Get model config from local file.

        Returns:
            Model configuration dict

        Raises:
            FileNotFoundError: If config.json not found
        """
        if self._config_cache is not None:
            return self._config_cache

        config_path = self.path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found at {config_path}")

        with config_path.open() as f:
            config = json.load(f)

        object.__setattr__(self, "_config_cache", config)
        return config

    def get_shard_url(
        self,
        pp_rank: int,
        tp_rank: int,
        _config: ShardConfig,
    ) -> str:
        """Get local path for shard.

        Args:
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            _config: Shard configuration (unused, local path is fixed)

        Returns:
            Local file path as string
        """
        # Check for pre-sharded files first
        shard_path = self.path / f"pp{pp_rank}_tp{tp_rank}.safetensors"
        if shard_path.exists():
            return str(shard_path)
        # Fall back to single model file
        model_path = self.path / "model.safetensors"
        if model_path.exists():
            return str(model_path)
        # Try PyTorch format
        pt_path = self.path / "pytorch_model.bin"
        return str(pt_path)

    def supports_pre_sharding(self) -> bool:
        """Check if local directory has pre-sharded weights."""
        # Check for any pp*_tp* files
        return any(self.path.glob("pp*_tp*.safetensors"))

    def get_credentials(self) -> dict[str, str] | None:
        """Local source doesn't need credentials."""
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "source_type": "local",
            "path": str(self.path),
        }


@dataclass
class DisTensorSource(WeightsSource):
    """disTensor cache weights source.

    Loads pre-sharded weights from disTensor's model cache. These are
    optimized for fast loading with common TP/PP configurations.

    Attributes:
        model_id: Model identifier in disTensor cache
        cache_url: Optional custom cache URL (defaults to public cache)
    """

    model_id: str
    cache_url: str | None = None
    _config_cache: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def _base_url(self) -> str:
        """Get base URL for cache."""
        return self.cache_url or "https://cache.distensor.dev"

    def get_config(self) -> dict[str, Any]:
        """Get model config from disTensor cache.

        Returns:
            Model configuration dict
        """
        if self._config_cache is not None:
            return self._config_cache

        # For now, return a stub config
        # In production, this would fetch from the cache service
        config: dict[str, Any] = {
            "model_id": self.model_id,
            "source": "distensor_cache",
        }
        object.__setattr__(self, "_config_cache", config)
        return config

    def get_shard_url(
        self,
        pp_rank: int,
        tp_rank: int,
        config: ShardConfig,
    ) -> str:
        """Get disTensor cache URL for shard.

        Args:
            pp_rank: Pipeline parallel rank
            tp_rank: Tensor parallel rank
            config: Shard configuration

        Returns:
            Cache URL for the shard
        """
        tp_degree = config.tp_degree
        pp_degree = config.pp_degree
        return (
            f"{self._base_url}/models/{self.model_id}/"
            f"tp{tp_degree}_pp{pp_degree}/pp{pp_rank}_tp{tp_rank}.safetensors"
        )

    def supports_pre_sharding(self) -> bool:
        """disTensor cache always has pre-sharded weights."""
        return True

    def get_credentials(self) -> dict[str, str] | None:
        """Get disTensor cache credentials if needed."""
        # Check for API key in environment
        api_key = os.environ.get("DISTENSOR_API_KEY")
        if api_key:
            return {"distensor_api_key": api_key}
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "source_type": "distensor",
            "model_id": self.model_id,
            "cache_url": self.cache_url,
        }


# Factory functions for convenient source creation
def huggingface(
    model_id: str,
    revision: str | None = None,
    token: str | None = None,
) -> HuggingFaceSource:
    """Create a HuggingFace weights source.

    Args:
        model_id: HuggingFace model ID (e.g., "meta-llama/Llama-3-70B")
        revision: Git revision (branch, tag, commit)
        token: Auth token for gated models

    Returns:
        HuggingFaceSource instance
    """
    return HuggingFaceSource(model_id=model_id, revision=revision, token=token)


def s3(
    path: str,
    region: str | None = None,
    profile: str | None = None,
) -> S3Source:
    """Create an S3 weights source.

    Args:
        path: S3 path in format "bucket/prefix"
        region: AWS region
        profile: AWS profile name

    Returns:
        S3Source instance
    """
    parts = path.split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    return S3Source(bucket=bucket, prefix=prefix, region=region, profile=profile)


def gcs(
    path: str,
    project: str | None = None,
) -> GCSSource:
    """Create a GCS weights source.

    Args:
        path: GCS path in format "bucket/prefix"
        project: GCP project ID

    Returns:
        GCSSource instance
    """
    parts = path.split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    return GCSSource(bucket=bucket, prefix=prefix, project=project)


def local(path: str | Path) -> LocalSource:
    """Create a local filesystem weights source.

    Args:
        path: Path to weights directory

    Returns:
        LocalSource instance
    """
    return LocalSource(path=Path(path))


def distensor(
    model_id: str,
    cache_url: str | None = None,
) -> DisTensorSource:
    """Create a disTensor cache weights source.

    Args:
        model_id: Model ID in disTensor cache
        cache_url: Optional custom cache URL

    Returns:
        DisTensorSource instance
    """
    return DisTensorSource(model_id=model_id, cache_url=cache_url)

