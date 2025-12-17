"""Tests for data sources."""

import tempfile
from pathlib import Path

import torch
from absl.testing import absltest

from distensor.core.exceptions import DataError
from distensor.data.sources import FileSource


class FileSourceDiscoveryTest(absltest.TestCase):
    """Tests for file discovery."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_discover_pt_files(self) -> None:
        """Test discovery of .pt files."""
        # Create test files
        for i in range(3):
            data = {"input_ids": torch.randint(0, 100, (10, 32))}
            torch.save(data, self.temp_path / f"shard_{i:03d}.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")

        self.assertEqual(source.num_files, 3)
        self.assertEqual(len(source.files), 3)
        # Sorted order
        self.assertEqual(source.files[0].name, "shard_000.pt")
        self.assertEqual(source.files[1].name, "shard_001.pt")
        self.assertEqual(source.files[2].name, "shard_002.pt")

    def test_discover_with_pattern(self) -> None:
        """Test discovery with specific pattern."""
        # Create mixed files
        torch.save({"x": torch.randn(5, 10)}, self.temp_path / "train_0.pt")
        torch.save({"x": torch.randn(5, 10)}, self.temp_path / "train_1.pt")
        torch.save({"x": torch.randn(5, 10)}, self.temp_path / "valid_0.pt")

        source = FileSource(self.temp_dir, pattern="train_*.pt")
        self.assertEqual(source.num_files, 2)

    def test_nonexistent_path_raises(self) -> None:
        """Test that nonexistent path raises DataError."""
        with self.assertRaises(DataError) as cm:
            FileSource("/nonexistent/path")
        self.assertIn("does not exist", str(cm.exception))

    def test_no_matching_files_raises(self) -> None:
        """Test that no matching files raises DataError."""
        # Create a file that doesn't match pattern
        torch.save({"x": torch.randn(5)}, self.temp_path / "data.pth")

        with self.assertRaises(DataError) as cm:
            FileSource(self.temp_dir, pattern="*.pt")
        self.assertIn("No files matching", str(cm.exception))


class FileSourceIterationTest(absltest.TestCase):
    """Tests for file source iteration."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_iterate_pt_file(self) -> None:
        """Test iteration over .pt file with dict of tensors."""
        data = {
            "input_ids": torch.randint(0, 100, (10, 32)),
            "labels": torch.randint(0, 10, (10,)),
        }
        torch.save(data, self.temp_path / "data.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")
        samples = list(source)

        self.assertEqual(len(samples), 10)
        for sample in samples:
            self.assertIn("input_ids", sample)
            self.assertIn("labels", sample)
            self.assertEqual(sample["input_ids"].shape, (32,))
            self.assertEqual(sample["labels"].shape, ())

    def test_iterate_multiple_files(self) -> None:
        """Test iteration across multiple files."""
        for i in range(3):
            data = {"x": torch.randn(5, 10)}
            torch.save(data, self.temp_path / f"file_{i}.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")
        samples = list(source)

        self.assertEqual(len(samples), 15)  # 3 files * 5 samples

    def test_iterate_single_tensor(self) -> None:
        """Test iteration over single tensor file."""
        data = torch.randn(20, 64)
        torch.save(data, self.temp_path / "tensor.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")
        samples = list(source)

        self.assertEqual(len(samples), 20)
        for sample in samples:
            self.assertIn("data", sample)
            self.assertEqual(sample["data"].shape, (64,))

    def test_length(self) -> None:
        """Test __len__ returns total samples."""
        for i in range(2):
            data = {"x": torch.randn(10, 5)}
            torch.save(data, self.temp_path / f"file_{i}.pt")

        source = FileSource(self.temp_dir, pattern="*.pt")
        self.assertEqual(len(source), 20)


class FileSourceNumpyTest(absltest.TestCase):
    """Tests for numpy file support."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_npy_file(self) -> None:
        """Test loading .npy files."""
        import numpy as np

        data = np.random.randn(10, 32).astype(np.float32)
        np.save(self.temp_path / "data.npy", data)

        source = FileSource(self.temp_dir, pattern="*.npy")
        samples = list(source)

        self.assertEqual(len(samples), 10)
        for sample in samples:
            self.assertIn("data", sample)
            self.assertEqual(sample["data"].shape, (32,))


class FileSourceJsonlTest(absltest.TestCase):
    """Tests for JSONL file support."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_jsonl_file(self) -> None:
        """Test loading .jsonl files."""
        import json

        with (self.temp_path / "data.jsonl").open("w") as f:
            for i in range(5):
                line = json.dumps(
                    {
                        "input_ids": list(range(i, i + 10)),
                        "labels": i,
                    }
                )
                f.write(line + "\n")

        source = FileSource(self.temp_dir, pattern="*.jsonl")
        samples = list(source)

        self.assertEqual(len(samples), 5)
        for sample in samples:
            self.assertIn("input_ids", sample)
            self.assertIn("labels", sample)


class FileSourceShuffleTest(absltest.TestCase):
    """Tests for shuffle functionality."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_shuffle_changes_order(self) -> None:
        """Test that shuffle changes file order."""
        for i in range(10):
            data = {"id": torch.tensor([i])}
            torch.save(data, self.temp_path / f"file_{i:03d}.pt")

        # Without shuffle - deterministic order
        source_no_shuffle = FileSource(self.temp_dir, shuffle=False)
        samples_no_shuffle = [s["id"].item() for s in source_no_shuffle]

        # With shuffle and seed
        source_shuffle = FileSource(self.temp_dir, shuffle=True, seed=42)
        samples_shuffle = [s["id"].item() for s in source_shuffle]

        # Different order
        self.assertNotEqual(samples_no_shuffle, samples_shuffle)

    def test_shuffle_reproducible_with_seed(self) -> None:
        """Test that same seed gives same order."""
        for i in range(10):
            data = {"id": torch.tensor([i])}
            torch.save(data, self.temp_path / f"file_{i:03d}.pt")

        source1 = FileSource(self.temp_dir, shuffle=True, seed=42)
        source2 = FileSource(self.temp_dir, shuffle=True, seed=42)

        samples1 = [s["id"].item() for s in source1]
        samples2 = [s["id"].item() for s in source2]

        self.assertEqual(samples1, samples2)


class FileSourceStateTest(absltest.TestCase):
    """Tests for state dict save/load."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_state_dict_roundtrip(self) -> None:
        """Test state dict save and load."""
        for i in range(3):
            data = {"x": torch.randn(5, 10)}
            torch.save(data, self.temp_path / f"file_{i}.pt")

        source = FileSource(self.temp_dir, shuffle=True, seed=123)
        source.set_epoch(3)

        state = source.state_dict()

        # Create new source and restore
        source2 = FileSource(self.temp_dir, shuffle=True, seed=123)
        source2.load_state_dict(state)

        self.assertEqual(source2.epoch, 3)

    def test_state_dict_contents(self) -> None:
        """Test state dict contains expected fields."""
        torch.save({"x": torch.randn(5)}, self.temp_path / "data.pt")

        source = FileSource(self.temp_dir, shuffle=True, seed=42)
        state = source.state_dict()

        self.assertIn("path", state)
        self.assertIn("pattern", state)
        self.assertIn("epoch", state)
        self.assertIn("shuffle", state)
        self.assertIn("seed", state)


if __name__ == "__main__":
    absltest.main()
