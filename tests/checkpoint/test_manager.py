"""Tests for checkpoint manager."""

import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.checkpoint import (
    CheckpointManager,
    CheckpointManifest,
    CheckpointOptions,
    load_checkpoint,
    save_checkpoint,
)
from distensor.checkpoint.storage import CompressionType
from distensor.core.config import ParallelConfig
from distensor.nn import DistributedModel, StageMapping
from distensor.optim import DistributedOptimizer


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(10, 20)
        self.linear2 = nn.Linear(20, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.linear1(x))
        return self.linear2(x)


def create_test_model() -> tuple[DistributedModel, DistributedOptimizer]:
    """Create a simple distributed model and optimizer for testing."""
    model = SimpleModel()
    config = ParallelConfig(pipeline_parallel=1)
    mapping = StageMapping.from_dict({0: ["linear1", "linear2"]})

    dist_model = DistributedModel(model, config, mapping)
    base_optimizer = torch.optim.Adam(dist_model.parameters(), lr=1e-3)
    dist_optimizer = DistributedOptimizer(base_optimizer, dist_model)

    return dist_model, dist_optimizer


class CheckpointManagerTest(absltest.TestCase):
    """Tests for CheckpointManager."""

    def test_init(self) -> None:
        """Test manager initialization."""
        manager = CheckpointManager()
        self.assertEqual(manager._default_compression, CompressionType.NONE)

    def test_init_with_compression(self) -> None:
        """Test manager initialization with compression."""
        manager = CheckpointManager(default_compression=CompressionType.GZIP)
        self.assertEqual(manager._default_compression, CompressionType.GZIP)

    def test_save_and_load_basic(self) -> None:
        """Test basic save and load."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manager = CheckpointManager()

            # Save
            manifest = manager.save(model, optimizer, path)

            self.assertIsInstance(manifest, CheckpointManifest)
            self.assertGreaterEqual(manifest.step, 0)

            # Create new model and load
            model2, optimizer2 = create_test_model()

            # Set different weights
            with torch.no_grad():
                for p in model2.parameters():
                    p.fill_(999.0)

            # Load
            extra = manager.load(model2, optimizer2, path)

            self.assertIsInstance(extra, dict)

            # Weights should match original
            for (n1, p1), (_n2, p2) in zip(
                model.named_parameters(),
                model2.named_parameters(),
                strict=True,
            ):
                self.assertTrue(
                    torch.allclose(p1, p2),
                    f"Parameter {n1} doesn't match",
                )

    def test_save_with_extra_metadata(self) -> None:
        """Test saving with extra metadata."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manager = CheckpointManager()

            manifest = manager.save(
                model, optimizer, path, extra={"best_loss": "0.5", "author": "test"}
            )

            self.assertEqual(manifest.metadata["best_loss"], "0.5")
            self.assertEqual(manifest.metadata["author"], "test")

    def test_save_without_optimizer(self) -> None:
        """Test saving without optimizer state."""
        model, _ = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manager = CheckpointManager()

            manifest = manager.save(model, None, path)

            self.assertFalse(manifest.has_optimizer_state())

    def test_save_with_options(self) -> None:
        """Test saving with custom options."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manager = CheckpointManager()

            options = CheckpointOptions(
                save_optimizer_state=False,
                compression=CompressionType.GZIP,
            )

            manifest = manager.save(model, optimizer, path, options=options)

            # Should not have optimizer state
            self.assertFalse(manifest.has_optimizer_state())

    def test_list_checkpoints(self) -> None:
        """Test listing checkpoints."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager()

            # Save multiple checkpoints
            manager.save(model, optimizer, str(Path(tmpdir) / "ckpt1"))
            manager.save(model, optimizer, str(Path(tmpdir) / "ckpt2"))

            manifests = manager.list_checkpoints(tmpdir)

            self.assertEqual(len(manifests), 2)

    def test_delete_checkpoint(self) -> None:
        """Test deleting a checkpoint."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manager = CheckpointManager()

            manager.save(model, optimizer, path)
            self.assertTrue(Path(path).exists())

            result = manager.delete_checkpoint(path)
            self.assertTrue(result)
            self.assertFalse(Path(path).exists())


class ConvenienceFunctionsTest(absltest.TestCase):
    """Tests for save_checkpoint and load_checkpoint functions."""

    def test_save_and_load_checkpoint(self) -> None:
        """Test save_checkpoint and load_checkpoint functions."""
        model, optimizer = create_test_model()

        # Get original weights
        original_weights = {name: param.clone() for name, param in model.named_parameters()}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")

            # Save
            manifest = save_checkpoint(model, optimizer, path)
            self.assertIsInstance(manifest, CheckpointManifest)

            # Modify weights
            with torch.no_grad():
                for p in model.parameters():
                    p.fill_(0.0)

            # Load
            extra = load_checkpoint(model, optimizer, path)
            self.assertIsInstance(extra, dict)

            # Weights should be restored
            for name, param in model.named_parameters():
                self.assertTrue(torch.allclose(param, original_weights[name]))

    def test_save_with_extra(self) -> None:
        """Test save_checkpoint with extra metadata."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")

            manifest = save_checkpoint(model, optimizer, path, extra={"key": "value"})

            self.assertEqual(manifest.metadata["key"], "value")

            # Load and verify extra is returned
            extra = load_checkpoint(model, optimizer, path)
            self.assertEqual(extra["key"], "value")


class CheckpointFileStructureTest(absltest.TestCase):
    """Tests for checkpoint file structure."""

    def test_checkpoint_creates_expected_files(self) -> None:
        """Test that checkpoint creates expected file structure."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")

            save_checkpoint(model, optimizer, path)

            checkpoint_dir = Path(path)

            # Should have manifest
            self.assertTrue((checkpoint_dir / "manifest.json").exists())

            # Should have model directory
            self.assertTrue((checkpoint_dir / "model").exists())

            # Should have optimizer directory
            self.assertTrue((checkpoint_dir / "optimizer").exists())

    def test_manifest_content(self) -> None:
        """Test manifest file content."""
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")

            save_checkpoint(model, optimizer, path)

            manifest_path = Path(path) / "manifest.json"
            manifest = CheckpointManifest.from_json(manifest_path.read_text())

            self.assertEqual(manifest.model_info.model_class, "SimpleModel")
            self.assertGreater(manifest.model_info.params_count, 0)
            self.assertGreater(len(manifest.shard_files), 0)

    def test_save_local_produces_single_shard_not_a_grid(self) -> None:
        """Regression: ``save_local`` must emit one shard file, not PPxTP.

        The pre-fix implementation looped ``pipeline_parallel x tensor_parallel``
        and wrote an empty ``{}`` state dict for every non-(0,0) cell —
        misleading structure with no actual sharding. Now there is
        exactly one model shard plus one optimizer shard regardless of
        the configured degrees; a reintroduced grid would balloon this
        count.
        """
        model, optimizer = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "checkpoint")
            manifest = save_checkpoint(model, optimizer, path)

            self.assertEqual(
                len(manifest.shard_files),
                1,
                f"save_local must emit exactly one model shard, got "
                f"{[s.filename for s in manifest.shard_files]}",
            )
            self.assertEqual(
                len(manifest.optimizer_state_files),
                1,
                f"save_local must emit exactly one optimizer shard, got "
                f"{[s.filename for s in manifest.optimizer_state_files]}",
            )

            # And no empty-dict disk files hanging around.
            checkpoint_dir = Path(path)
            model_files = list((checkpoint_dir / "model").glob("*.pt"))
            opt_files = list((checkpoint_dir / "optimizer").glob("*.pt"))
            self.assertEqual(len(model_files), 1, f"unexpected model files: {model_files}")
            self.assertEqual(len(opt_files), 1, f"unexpected optimizer files: {opt_files}")


if __name__ == "__main__":
    absltest.main()
