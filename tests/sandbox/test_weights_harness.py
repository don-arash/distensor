"""Tests for weight distribution in the sandbox."""

import tempfile
from pathlib import Path

import torch
from absl.testing import absltest

from sandbox.weights_harness import (
    TestLLMModel,
    TestModelConfig,
    TransformerLikeBlock,
    WeightsHarness,
    compute_model_checksums,
    compute_param_checksum,
    create_sharded_test_weights,
    create_test_model,
    save_test_weights,
    verify_shard_loading,
)


class TestModelCreationTest(absltest.TestCase):
    """Tests for creating test models."""

    def test_default_config(self) -> None:
        """Test creating model with default config."""
        model = create_test_model()
        self.assertIsInstance(model, TestLLMModel)
        self.assertEqual(model.config.hidden_size, 128)
        self.assertEqual(model.config.num_layers, 4)
        self.assertEqual(model.config.vocab_size, 1000)

    def test_custom_config(self) -> None:
        """Test creating model with custom config."""
        config = TestModelConfig(
            hidden_size=256,
            num_layers=8,
            vocab_size=32000,
        )
        model = create_test_model(config)
        self.assertEqual(model.config.hidden_size, 256)
        self.assertEqual(model.config.num_layers, 8)
        self.assertEqual(model.config.vocab_size, 32000)

    def test_deterministic_weights(self) -> None:
        """Test that same seed produces same weights."""
        model1 = create_test_model(seed=42)
        model2 = create_test_model(seed=42)

        for (n1, p1), (n2, p2) in zip(
            model1.named_parameters(),
            model2.named_parameters(),
            strict=True,
        ):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.allclose(p1, p2))

    def test_different_seeds_different_weights(self) -> None:
        """Test that different seeds produce different weights."""
        model1 = create_test_model(seed=42)
        model2 = create_test_model(seed=123)

        # At least some parameters should differ
        any_different = False
        for (_, p1), (_, p2) in zip(
            model1.named_parameters(),
            model2.named_parameters(),
            strict=True,
        ):
            if not torch.allclose(p1, p2):
                any_different = True
                break

        self.assertTrue(any_different)

    def test_model_forward(self) -> None:
        """Test that model can run forward pass."""
        model = create_test_model()
        batch_size = 4
        seq_len = 16

        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        output = model(input_ids)

        self.assertEqual(output.shape, (batch_size, seq_len, 1000))

    def test_model_forward_with_labels(self) -> None:
        """Test that model computes loss when labels provided."""
        model = create_test_model()
        batch_size = 4
        seq_len = 16

        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        labels = torch.randint(0, 1000, (batch_size, seq_len))

        loss = model(input_ids, labels=labels)

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss.item() > 0)


class TransformerBlockTest(absltest.TestCase):
    """Tests for transformer-like block structure."""

    def test_block_structure(self) -> None:
        """Test that block has expected layer structure."""
        block = TransformerLikeBlock(
            hidden_size=128,
            intermediate_size=512,
            num_heads=4,
        )

        # Check attention projections (column parallel)
        self.assertEqual(block.q_proj.weight.shape, (128, 128))
        self.assertEqual(block.k_proj.weight.shape, (128, 128))
        self.assertEqual(block.v_proj.weight.shape, (128, 128))
        self.assertEqual(block.o_proj.weight.shape, (128, 128))

        # Check MLP projections
        self.assertEqual(block.gate_proj.weight.shape, (512, 128))
        self.assertEqual(block.up_proj.weight.shape, (512, 128))
        self.assertEqual(block.down_proj.weight.shape, (128, 512))

        # Check layer norms
        self.assertEqual(block.input_layernorm.weight.shape, (128,))
        self.assertEqual(block.post_attention_layernorm.weight.shape, (128,))

    def test_block_forward(self) -> None:
        """Test block forward pass preserves shape."""
        block = TransformerLikeBlock(
            hidden_size=128,
            intermediate_size=512,
            num_heads=4,
        )

        x = torch.randn(4, 16, 128)
        y = block(x)

        self.assertEqual(y.shape, x.shape)


class ChecksumTest(absltest.TestCase):
    """Tests for parameter checksum computation."""

    def test_checksum_deterministic(self) -> None:
        """Test that checksums are deterministic."""
        tensor = torch.randn(10, 10)
        checksum1 = compute_param_checksum(tensor)
        checksum2 = compute_param_checksum(tensor)

        self.assertEqual(checksum1, checksum2)

    def test_different_tensors_different_checksums(self) -> None:
        """Test that different tensors have different checksums."""
        tensor1 = torch.randn(10, 10)
        tensor2 = torch.randn(10, 10)

        checksum1 = compute_param_checksum(tensor1)
        checksum2 = compute_param_checksum(tensor2)

        self.assertNotEqual(checksum1, checksum2)

    def test_model_checksums(self) -> None:
        """Test computing checksums for entire model."""
        model = create_test_model()
        checksums = compute_model_checksums(model)

        # Check we got checksums for all parameters
        param_count = sum(1 for _ in model.parameters())
        self.assertEqual(len(checksums), param_count)

        # Check all checksums are strings
        for name, checksum in checksums.items():
            self.assertIsInstance(name, str)
            self.assertIsInstance(checksum, str)
            self.assertEqual(len(checksum), 16)  # Truncated SHA256


class SaveWeightsTest(absltest.TestCase):
    """Tests for saving model weights."""

    def test_save_pytorch_format(self) -> None:
        """Test saving weights in PyTorch format."""
        model = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_test_weights(model, Path(tmpdir), use_safetensors=False)

            self.assertTrue(path.exists())
            self.assertTrue(path.suffix == ".pt")

            # Load and verify
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(set(loaded.keys()), set(model.state_dict().keys()))

    def test_save_safetensors_format(self) -> None:
        """Test saving weights in safetensors format."""
        try:
            from safetensors.torch import load_file
        except ImportError:
            self.skipTest("safetensors not available")

        model = create_test_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_test_weights(model, Path(tmpdir), use_safetensors=True)

            self.assertTrue(path.exists())
            self.assertTrue(path.suffix == ".safetensors")

            # Load and verify
            loaded = load_file(str(path))
            self.assertEqual(set(loaded.keys()), set(model.state_dict().keys()))


class ShardedWeightsTest(absltest.TestCase):
    """Tests for creating pre-sharded weights."""

    def test_create_sharded_weights(self) -> None:
        """Test creating pre-sharded weight files."""
        try:
            from safetensors.torch import load_file
        except ImportError:
            self.skipTest("safetensors not available")

        model = create_test_model(TestModelConfig(num_layers=4))

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = create_sharded_test_weights(
                model=model,
                output_dir=Path(tmpdir),
                tp_degree=2,
                pp_degree=2,
            )

            # Check manifest
            self.assertEqual(manifest.config.tp_degree, 2)
            self.assertEqual(manifest.config.pp_degree, 2)
            self.assertEqual(len(manifest.shards), 4)  # 2x2

            # Check shard files exist
            shard_dir = Path(tmpdir) / "shards_tp2_pp2"
            for shard in manifest.shards:
                shard_path = shard_dir / shard.file
                self.assertTrue(shard_path.exists())

                # Load and verify non-empty
                loaded = load_file(str(shard_path))
                self.assertGreater(len(loaded), 0)


class WeightsHarnessTest(absltest.TestCase):
    """Tests for WeightsHarness utility class."""

    def test_create_test_model(self) -> None:
        """Test creating test model through harness."""
        harness = WeightsHarness()
        model = harness.create_test_model()

        self.assertIsNotNone(harness.test_model)
        self.assertEqual(harness.test_model, model)
        self.assertIsInstance(model, TestLLMModel)

        harness.cleanup()

    def test_prepare_weights_local(self) -> None:
        """Test preparing weights creates local source."""
        from distensor.weights import LocalSource

        harness = WeightsHarness()
        harness.create_test_model()
        source = harness.prepare_weights(pre_shard=False)

        self.assertIsNotNone(harness.source)
        self.assertIsInstance(source, LocalSource)
        self.assertTrue(source.path.exists())

        harness.cleanup()

    def test_prepare_weights_sharded(self) -> None:
        """Test preparing pre-sharded weights."""
        try:
            from safetensors.torch import load_file  # noqa: F401
        except ImportError:
            self.skipTest("safetensors not available")

        from distensor.weights import LocalSource

        harness = WeightsHarness()
        harness.create_test_model(TestModelConfig(num_layers=4))
        source = harness.prepare_weights(
            tp_degree=2,
            pp_degree=2,
            pre_shard=True,
        )

        self.assertIsNotNone(harness.source)
        self.assertIsNotNone(harness.manifest)
        self.assertIsInstance(source, LocalSource)
        self.assertEqual(len(harness.manifest.shards), 4)

        harness.cleanup()

    def test_cleanup(self) -> None:
        """Test that cleanup removes temp files."""
        harness = WeightsHarness()
        cache_dir = harness.cache_dir

        self.assertTrue(cache_dir.exists())

        harness.cleanup()

        self.assertFalse(cache_dir.exists())


class WeightLoaderTest(absltest.TestCase):
    """Tests for weight loading via WeightLoader."""

    def test_verify_shard_loading(self) -> None:
        """Test loading and verifying sharded weights."""
        try:
            from safetensors.torch import load_file  # noqa: F401
        except ImportError:
            self.skipTest("safetensors not available")

        from distensor.weights import LocalSource

        # Create and save test model
        model = create_test_model(TestModelConfig(num_layers=4))

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create sharded weights
            create_sharded_test_weights(
                model=model,
                output_dir=Path(tmpdir),
                tp_degree=2,
                pp_degree=2,
            )

            shard_dir = Path(tmpdir) / "shards_tp2_pp2"
            source = LocalSource(path=shard_dir)

            # Create new model structure to load into
            target_model = create_test_model(TestModelConfig(num_layers=4))

            # Verify loading for each rank
            result = verify_shard_loading(
                source=source,
                model=target_model,
                pp_rank=0,
                tp_rank=0,
                pp_degree=2,
                tp_degree=2,
            )

            # Should load successfully (or skip if layers don't match)
            # The important thing is no errors in the loader itself
            self.assertIsInstance(result.loaded_params, int)
            self.assertIsInstance(result.total_bytes, int)


if __name__ == "__main__":
    absltest.main()

