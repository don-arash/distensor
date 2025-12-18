"""Tests for checkpoint storage backends."""

import tempfile
from pathlib import Path

from absl.testing import absltest

from distensor.checkpoint.storage import (
    CompressionType,
    LocalStorage,
    compress_data,
    decompress_data,
    get_storage_backend,
)
from distensor.core.exceptions import CheckpointError


class CompressionTest(absltest.TestCase):
    """Tests for compression utilities."""

    def test_no_compression(self) -> None:
        """Test that NONE compression returns data unchanged."""
        data = b"test data for compression"
        compressed = compress_data(data, CompressionType.NONE)
        self.assertEqual(compressed, data)

        decompressed = decompress_data(compressed, CompressionType.NONE)
        self.assertEqual(decompressed, data)

    def test_gzip_compression(self) -> None:
        """Test gzip compression and decompression."""
        data = b"test data for compression " * 100  # Repetitive data compresses well
        compressed = compress_data(data, CompressionType.GZIP)

        # Should be smaller
        self.assertLess(len(compressed), len(data))

        # Should decompress correctly
        decompressed = decompress_data(compressed, CompressionType.GZIP)
        self.assertEqual(decompressed, data)

    def test_gzip_empty_data(self) -> None:
        """Test gzip with empty data."""
        data = b""
        compressed = compress_data(data, CompressionType.GZIP)
        decompressed = decompress_data(compressed, CompressionType.GZIP)
        self.assertEqual(decompressed, data)


class LocalStorageTest(absltest.TestCase):
    """Tests for LocalStorage backend."""

    def test_init_creates_root(self) -> None:
        """Test that init creates the root directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "new_dir"
            self.assertFalse(root.exists())

            storage = LocalStorage(root)
            self.assertTrue(root.exists())
            self.assertEqual(storage.root, root)

    def test_write_and_read(self) -> None:
        """Test basic write and read operations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            data = b"test content"

            storage.write("test.txt", data)
            result = storage.read("test.txt")

            self.assertEqual(result, data)

    def test_write_creates_parent_dirs(self) -> None:
        """Test that write creates parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            data = b"nested content"

            storage.write("a/b/c/test.txt", data)
            result = storage.read("a/b/c/test.txt")

            self.assertEqual(result, data)

    def test_read_nonexistent_raises(self) -> None:
        """Test that reading nonexistent file raises CheckpointError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)

            with self.assertRaises(CheckpointError):
                storage.read("nonexistent.txt")

    def test_exists(self) -> None:
        """Test exists method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)

            self.assertFalse(storage.exists("test.txt"))

            storage.write("test.txt", b"data")
            self.assertTrue(storage.exists("test.txt"))

    def test_delete_file(self) -> None:
        """Test deleting a file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            storage.write("test.txt", b"data")

            self.assertTrue(storage.exists("test.txt"))

            storage.delete("test.txt")
            self.assertFalse(storage.exists("test.txt"))

    def test_delete_directory(self) -> None:
        """Test deleting a directory recursively."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            storage.write("dir/file1.txt", b"data1")
            storage.write("dir/file2.txt", b"data2")

            self.assertTrue(storage.exists("dir/file1.txt"))

            storage.delete("dir")
            self.assertFalse(storage.exists("dir"))
            self.assertFalse(storage.exists("dir/file1.txt"))

    def test_rename(self) -> None:
        """Test renaming a file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            storage.write("old.txt", b"data")

            storage.rename("old.txt", "new.txt")

            self.assertFalse(storage.exists("old.txt"))
            self.assertTrue(storage.exists("new.txt"))
            self.assertEqual(storage.read("new.txt"), b"data")

    def test_rename_creates_parent_dirs(self) -> None:
        """Test that rename creates parent directories for destination."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            storage.write("old.txt", b"data")

            storage.rename("old.txt", "new/path/file.txt")

            self.assertTrue(storage.exists("new/path/file.txt"))

    def test_list_files(self) -> None:
        """Test listing files with prefix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            storage.write("dir/file1.txt", b"1")
            storage.write("dir/file2.txt", b"2")
            storage.write("other/file3.txt", b"3")

            files = storage.list("dir")
            self.assertEqual(len(files), 2)
            self.assertIn("dir/file1.txt", files)
            self.assertIn("dir/file2.txt", files)

    def test_list_empty_dir(self) -> None:
        """Test listing empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            files = storage.list("nonexistent")
            self.assertEqual(files, [])

    def test_write_atomic(self) -> None:
        """Test atomic write operation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = LocalStorage(tmpdir)
            data = b"atomic data"

            storage.write_atomic("test.txt", data)

            self.assertEqual(storage.read("test.txt"), data)
            # Temp file should not exist
            self.assertFalse(storage.exists("test.txt.tmp"))


class GetStorageBackendTest(absltest.TestCase):
    """Tests for get_storage_backend function."""

    def test_local_path(self) -> None:
        """Test parsing local filesystem path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}/checkpoint"
            storage, rel_path = get_storage_backend(path)

            self.assertIsInstance(storage, LocalStorage)
            self.assertEqual(rel_path, "checkpoint")

    def test_file_url(self) -> None:
        """Test parsing file:// URL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"file://{tmpdir}/checkpoint"
            storage, rel_path = get_storage_backend(path)

            self.assertIsInstance(storage, LocalStorage)
            self.assertEqual(rel_path, "checkpoint")

    def test_s3_url(self) -> None:
        """Test parsing s3:// URL structure."""
        # Just test URL parsing, not actual S3 operations
        path = "s3://my-bucket/path/to/checkpoint"

        # This would raise CheckpointError if boto3 not installed,
        # which is fine for testing URL parsing
        try:
            _storage, rel_path = get_storage_backend(path)
            self.assertEqual(rel_path, "checkpoint")
        except CheckpointError as e:
            # boto3 not installed, that's OK
            self.assertIn("boto3", str(e).lower())

    def test_gs_url(self) -> None:
        """Test parsing gs:// URL structure."""
        path = "gs://my-bucket/path/to/checkpoint"

        try:
            _storage, rel_path = get_storage_backend(path)
            self.assertEqual(rel_path, "checkpoint")
        except CheckpointError as e:
            # google-cloud-storage not installed, that's OK
            self.assertIn("google", str(e).lower())


if __name__ == "__main__":
    absltest.main()
