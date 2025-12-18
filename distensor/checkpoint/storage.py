"""Storage backend abstraction for checkpoints.

Provides a unified interface for storing checkpoints on local filesystem,
S3, or GCS with support for atomic writes.
"""

from __future__ import annotations

import gzip
import os
import shutil
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

from distensor.core.exceptions import CheckpointError


class CompressionType(Enum):
    """Compression algorithms for checkpoint data."""

    NONE = "none"
    GZIP = "gzip"
    LZ4 = "lz4"
    ZSTD = "zstd"


def compress_data(data: bytes, compression: CompressionType) -> bytes:
    """Compress data using the specified algorithm.

    Args:
        data: Raw bytes to compress
        compression: Compression algorithm to use

    Returns:
        Compressed bytes

    Raises:
        CheckpointError: If compression library is not available
    """
    if compression == CompressionType.NONE:
        return data
    if compression == CompressionType.GZIP:
        return gzip.compress(data)
    if compression == CompressionType.LZ4:
        try:
            import lz4.frame
        except ImportError as e:
            raise CheckpointError(
                "lz4 is required for LZ4 compression. Install with: pip install lz4",
                {"compression": compression.value},
            ) from e
        return lz4.frame.compress(data)
    if compression == CompressionType.ZSTD:
        try:
            import zstandard as zstd
        except ImportError as e:
            raise CheckpointError(
                "zstandard is required for ZSTD compression. Install with: pip install zstandard",
                {"compression": compression.value},
            ) from e
        cctx = zstd.ZstdCompressor()
        return cctx.compress(data)
    raise CheckpointError(f"Unknown compression type: {compression}", {})


def decompress_data(data: bytes, compression: CompressionType) -> bytes:
    """Decompress data using the specified algorithm.

    Args:
        data: Compressed bytes
        compression: Compression algorithm used

    Returns:
        Decompressed bytes

    Raises:
        CheckpointError: If compression library is not available
    """
    if compression == CompressionType.NONE:
        return data
    if compression == CompressionType.GZIP:
        return gzip.decompress(data)
    if compression == CompressionType.LZ4:
        try:
            import lz4.frame
        except ImportError as e:
            raise CheckpointError(
                "lz4 is required for LZ4 decompression. Install with: pip install lz4",
                {"compression": compression.value},
            ) from e
        return lz4.frame.decompress(data)
    if compression == CompressionType.ZSTD:
        try:
            import zstandard as zstd
        except ImportError as e:
            raise CheckpointError(
                "zstandard is required for ZSTD decompression. Install with: pip install zstandard",
                {"compression": compression.value},
            ) from e
        dctx = zstd.ZstdDecompressor()
        return dctx.decompress(data)
    raise CheckpointError(f"Unknown compression type: {compression}", {})


class StorageBackend(ABC):
    """Abstract base class for checkpoint storage backends.

    StorageBackend provides a unified interface for storing and retrieving
    checkpoint files from various storage systems. All implementations
    support atomic writes via write-to-temp-then-rename pattern.
    """

    @abstractmethod
    def write(self, path: str, data: bytes) -> None:
        """Write data to storage.

        Implementations should write atomically where possible.

        Args:
            path: Destination path (relative to storage root)
            data: Bytes to write
        """

    @abstractmethod
    def read(self, path: str) -> bytes:
        """Read data from storage.

        Args:
            path: Path to read from

        Returns:
            File contents as bytes

        Raises:
            CheckpointError: If file does not exist or cannot be read
        """

    @abstractmethod
    def list(self, prefix: str) -> list[str]:
        """List files matching a prefix.

        Args:
            prefix: Path prefix to match

        Returns:
            List of matching file paths
        """

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Check if a file exists.

        Args:
            path: Path to check

        Returns:
            True if file exists
        """

    @abstractmethod
    def delete(self, path: str) -> None:
        """Delete a file.

        Args:
            path: Path to delete

        Raises:
            CheckpointError: If deletion fails
        """

    @abstractmethod
    def rename(self, src: str, dst: str) -> None:
        """Rename/move a file atomically.

        Args:
            src: Source path
            dst: Destination path

        Raises:
            CheckpointError: If rename fails
        """

    def write_atomic(self, path: str, data: bytes) -> None:
        """Write data atomically using temp file and rename.

        Args:
            path: Destination path
            data: Bytes to write
        """
        import contextlib

        tmp_path = f"{path}.tmp.{os.getpid()}"
        try:
            self.write(tmp_path, data)
            self.rename(tmp_path, path)
        except Exception:
            # Clean up temp file on failure
            with contextlib.suppress(Exception):
                self.delete(tmp_path)
            raise


class LocalStorage(StorageBackend):
    """Local filesystem storage backend.

    Stores checkpoints on the local filesystem with atomic write support.

    Attributes:
        root: Base directory for all checkpoint files
    """

    def __init__(self, root: str | Path) -> None:
        """Initialize local storage.

        Args:
            root: Base directory for checkpoint files
        """
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        """Get the root directory."""
        return self._root

    def _resolve(self, path: str) -> Path:
        """Resolve path relative to root."""
        return self._root / path.lstrip("/")

    def write(self, path: str, data: bytes) -> None:
        """Write data to local filesystem."""
        full_path = self._resolve(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)

    def read(self, path: str) -> bytes:
        """Read data from local filesystem."""
        full_path = self._resolve(path)
        if not full_path.exists():
            raise CheckpointError(
                f"File not found: {full_path}",
                {"path": str(full_path)},
            )
        return full_path.read_bytes()

    def list(self, prefix: str) -> list[str]:
        """List files matching prefix."""
        prefix_path = self._resolve(prefix)
        if prefix_path.is_file():
            return [prefix]

        if not prefix_path.exists():
            # Check parent for partial matches
            parent = prefix_path.parent
            if parent.exists():
                name_prefix = prefix_path.name
                return [
                    str(p.relative_to(self._root))
                    for p in parent.iterdir()
                    if p.name.startswith(name_prefix)
                ]
            return []

        # List all files under prefix directory
        return [
            str(p.relative_to(self._root))
            for p in prefix_path.rglob("*")
            if p.is_file()
        ]

    def exists(self, path: str) -> bool:
        """Check if file exists."""
        return self._resolve(path).exists()

    def delete(self, path: str) -> None:
        """Delete a file or directory."""
        full_path = self._resolve(path)
        if full_path.is_dir():
            shutil.rmtree(full_path)
        elif full_path.exists():
            full_path.unlink()

    def rename(self, src: str, dst: str) -> None:
        """Rename/move a file atomically."""
        src_path = self._resolve(src)
        dst_path = self._resolve(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.rename(dst_path)


class S3Storage(StorageBackend):
    """AWS S3 storage backend.

    Stores checkpoints in an S3 bucket with atomic write support via
    multipart uploads.

    Attributes:
        bucket: S3 bucket name
        prefix: Key prefix for all files
        region: AWS region
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        region: str | None = None,
        profile: str | None = None,
    ) -> None:
        """Initialize S3 storage.

        Args:
            bucket: S3 bucket name
            prefix: Optional key prefix
            region: AWS region
            profile: AWS profile name

        Raises:
            CheckpointError: If boto3 is not installed
        """
        try:
            import boto3
        except ImportError as e:
            raise CheckpointError(
                "boto3 is required for S3Storage. Install with: pip install boto3",
                {},
            ) from e

        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._region = region
        self._profile = profile

        session = boto3.Session(profile_name=profile, region_name=region)
        self._client = session.client("s3")

    @property
    def bucket(self) -> str:
        """Get the bucket name."""
        return self._bucket

    @property
    def prefix(self) -> str:
        """Get the key prefix."""
        return self._prefix

    def _key(self, path: str) -> str:
        """Construct full S3 key from path."""
        path = path.lstrip("/")
        if self._prefix:
            return f"{self._prefix}/{path}"
        return path

    def write(self, path: str, data: bytes) -> None:
        """Write data to S3."""
        key = self._key(path)
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data)

    def read(self, path: str) -> bytes:
        """Read data from S3."""
        key = self._key(path)
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            return response["Body"].read()
        except self._client.exceptions.NoSuchKey as e:
            raise CheckpointError(
                f"S3 object not found: s3://{self._bucket}/{key}",
                {"bucket": self._bucket, "key": key},
            ) from e

    def list(self, prefix: str) -> list[str]:
        """List objects matching prefix."""
        full_prefix = self._key(prefix)
        paginator = self._client.get_paginator("list_objects_v2")
        results = []
        for page in paginator.paginate(Bucket=self._bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                # Strip prefix to get relative path
                if self._prefix:
                    key = key[len(self._prefix) + 1 :]
                results.append(key)
        return results

    def exists(self, path: str) -> bool:
        """Check if object exists."""
        key = self._key(path)
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception:
            return False

    def delete(self, path: str) -> None:
        """Delete an object."""
        key = self._key(path)
        self._client.delete_object(Bucket=self._bucket, Key=key)

    def rename(self, src: str, dst: str) -> None:
        """Rename/move an object (copy + delete)."""
        src_key = self._key(src)
        dst_key = self._key(dst)

        # S3 doesn't have rename, so copy then delete
        self._client.copy_object(
            Bucket=self._bucket,
            CopySource={"Bucket": self._bucket, "Key": src_key},
            Key=dst_key,
        )
        self._client.delete_object(Bucket=self._bucket, Key=src_key)


class GCSStorage(StorageBackend):
    """Google Cloud Storage backend.

    Stores checkpoints in a GCS bucket with atomic write support.

    Attributes:
        bucket: GCS bucket name
        prefix: Blob prefix for all files
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        project: str | None = None,
    ) -> None:
        """Initialize GCS storage.

        Args:
            bucket: GCS bucket name
            prefix: Optional blob prefix
            project: GCP project ID

        Raises:
            CheckpointError: If google-cloud-storage is not installed
        """
        try:
            from google.cloud import storage
        except ImportError as e:
            raise CheckpointError(
                "google-cloud-storage is required for GCSStorage. "
                "Install with: pip install google-cloud-storage",
                {},
            ) from e

        self._bucket_name = bucket
        self._prefix = prefix.strip("/")
        self._project = project

        client = storage.Client(project=project)
        self._bucket = client.bucket(bucket)

    @property
    def bucket(self) -> str:
        """Get the bucket name."""
        return self._bucket_name

    @property
    def prefix(self) -> str:
        """Get the blob prefix."""
        return self._prefix

    def _blob_name(self, path: str) -> str:
        """Construct full blob name from path."""
        path = path.lstrip("/")
        if self._prefix:
            return f"{self._prefix}/{path}"
        return path

    def write(self, path: str, data: bytes) -> None:
        """Write data to GCS."""
        blob = self._bucket.blob(self._blob_name(path))
        blob.upload_from_string(data)

    def read(self, path: str) -> bytes:
        """Read data from GCS."""
        blob = self._bucket.blob(self._blob_name(path))
        if not blob.exists():
            raise CheckpointError(
                f"GCS blob not found: gs://{self._bucket_name}/{self._blob_name(path)}",
                {"bucket": self._bucket_name, "blob": self._blob_name(path)},
            )
        return blob.download_as_bytes()

    def list(self, prefix: str) -> list[str]:
        """List blobs matching prefix."""
        full_prefix = self._blob_name(prefix)
        blobs = self._bucket.list_blobs(prefix=full_prefix)
        results = []
        for blob in blobs:
            name = blob.name
            if self._prefix:
                name = name[len(self._prefix) + 1 :]
            results.append(name)
        return results

    def exists(self, path: str) -> bool:
        """Check if blob exists."""
        blob = self._bucket.blob(self._blob_name(path))
        return blob.exists()

    def delete(self, path: str) -> None:
        """Delete a blob."""
        blob = self._bucket.blob(self._blob_name(path))
        blob.delete()

    def rename(self, src: str, dst: str) -> None:
        """Rename/move a blob (copy + delete)."""
        src_blob = self._bucket.blob(self._blob_name(src))
        dst_blob = self._bucket.blob(self._blob_name(dst))

        # GCS doesn't have rename, so copy then delete
        self._bucket.copy_blob(src_blob, self._bucket, dst_blob.name)
        src_blob.delete()


def get_storage_backend(path: str) -> tuple[StorageBackend, str]:
    """Get appropriate storage backend for a path.

    Parses the path prefix to determine the storage type:
    - s3://bucket/prefix -> S3Storage
    - gs://bucket/prefix -> GCSStorage
    - file:///path or /path -> LocalStorage

    Args:
        path: Storage path with optional scheme

    Returns:
        Tuple of (StorageBackend, relative_path)
    """
    if path.startswith("s3://"):
        # Parse s3://bucket/prefix/path
        parts = path[5:].split("/", 1)
        bucket = parts[0]
        remainder = parts[1] if len(parts) > 1 else ""

        # Split remainder into prefix (directory) and relative path
        if "/" in remainder:
            prefix, rel_path = remainder.rsplit("/", 1)
        else:
            prefix = ""
            rel_path = remainder

        return S3Storage(bucket=bucket, prefix=prefix), rel_path

    if path.startswith("gs://"):
        # Parse gs://bucket/prefix/path
        parts = path[5:].split("/", 1)
        bucket = parts[0]
        remainder = parts[1] if len(parts) > 1 else ""

        if "/" in remainder:
            prefix, rel_path = remainder.rsplit("/", 1)
        else:
            prefix = ""
            rel_path = remainder

        return GCSStorage(bucket=bucket, prefix=prefix), rel_path

    # Local filesystem
    if path.startswith("file://"):
        path = path[7:]

    # Use parent as root, filename as relative path
    path_obj = Path(path)
    return LocalStorage(path_obj.parent), path_obj.name

