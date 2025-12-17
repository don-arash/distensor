"""Tests for large model support utilities."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.nn import StageMapping
from distensor.nn.large_model import (
    ModelConfig,
    WeightsSource,
    detect_model_config,
    estimate_model_size,
    get_model_structure,
    get_module_names,
    is_meta_device,
    validate_sharding_for_model,
)


class SimpleModel(nn.Module):
    """Simple test model."""

    def __init__(self) -> None:
        super().__init__()
        self.layer0 = nn.Linear(64, 64)
        self.layer1 = nn.Linear(64, 64)

    def forward(self, x):
        return self.layer1(self.layer0(x))


class IsMetaDeviceTest(absltest.TestCase):
    """Tests for is_meta_device function."""

    def test_cpu_model_not_meta(self) -> None:
        """Test CPU model is not on meta device."""
        model = nn.Linear(10, 5)
        self.assertFalse(is_meta_device(model))

    def test_meta_model_is_meta(self) -> None:
        """Test meta device model is detected."""
        with torch.device("meta"):
            model = nn.Linear(10, 5)
        self.assertTrue(is_meta_device(model))


class GetModelStructureTest(absltest.TestCase):
    """Tests for get_model_structure function."""

    def test_get_structure(self) -> None:
        """Test extracting model structure."""
        model = nn.Linear(512, 256)
        structure = get_model_structure(model)

        self.assertIn("weight", structure)
        self.assertIn("bias", structure)
        self.assertEqual(structure["weight"], (256, 512))
        self.assertEqual(structure["bias"], (256,))

    def test_get_structure_meta_device(self) -> None:
        """Test structure extraction works on meta device."""
        with torch.device("meta"):
            model = nn.Linear(512, 256)
        structure = get_model_structure(model)

        self.assertEqual(structure["weight"], (256, 512))


class GetModuleNamesTest(absltest.TestCase):
    """Tests for get_module_names function."""

    def test_get_names(self) -> None:
        """Test getting module names."""
        model = SimpleModel()
        names = get_module_names(model)

        self.assertIn("layer0", names)
        self.assertIn("layer1", names)

    def test_nested_names(self) -> None:
        """Test nested module names."""
        model = nn.Sequential(
            nn.Linear(10, 10),
            nn.Sequential(nn.Linear(10, 10), nn.ReLU()),
        )
        names = get_module_names(model)

        self.assertIn("0", names)
        self.assertIn("1", names)
        self.assertIn("1.0", names)
        self.assertIn("1.1", names)


class EstimateModelSizeTest(absltest.TestCase):
    """Tests for estimate_model_size function."""

    def test_estimate_linear_size(self) -> None:
        """Test size estimation for linear layer."""
        model = nn.Linear(1024, 1024, bias=False)
        # 1024 * 1024 * 4 bytes = 4 MB = 0.004 GB
        size = estimate_model_size(model)
        self.assertAlmostEqual(size, 0.004, places=3)

    def test_estimate_fp16_size(self) -> None:
        """Test size estimation for float16."""
        model = nn.Linear(1024, 1024, bias=False)
        size = estimate_model_size(model, dtype=torch.float16)
        # 1024 * 1024 * 2 bytes = 2 MB = 0.002 GB
        self.assertAlmostEqual(size, 0.002, places=3)


class DetectModelConfigTest(absltest.TestCase):
    """Tests for detect_model_config function."""

    def test_detect_embedding(self) -> None:
        """Test detecting embedding config."""
        model = nn.Embedding(10000, 512)
        config = detect_model_config(model)

        self.assertEqual(config.vocab_size, 10000)
        self.assertEqual(config.hidden_size, 512)

    def test_detect_num_layers(self) -> None:
        """Test detecting number of layers."""

        class LayeredModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(4)])

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

        model = LayeredModel()
        config = detect_model_config(model)

        self.assertEqual(config.num_layers, 4)


class WeightsSourceTest(absltest.TestCase):
    """Tests for WeightsSource class."""

    def test_from_huggingface(self) -> None:
        """Test HuggingFace source creation."""
        source = WeightsSource.from_huggingface("meta-llama/Llama-2-7b", token="secret")

        self.assertEqual(source.source_type, "huggingface")
        self.assertEqual(source.path, "meta-llama/Llama-2-7b")
        self.assertEqual(source.token, "secret")

    def test_from_local(self) -> None:
        """Test local source creation."""
        source = WeightsSource.from_local("/path/to/weights")

        self.assertEqual(source.source_type, "local")
        self.assertEqual(source.path, "/path/to/weights")

    def test_from_url(self) -> None:
        """Test URL source creation."""
        source = WeightsSource.from_url("https://example.com/weights.bin")

        self.assertEqual(source.source_type, "url")
        self.assertEqual(source.path, "https://example.com/weights.bin")

    def test_to_dict_hides_token(self) -> None:
        """Test token is not leaked in serialization."""
        source = WeightsSource.from_huggingface("model", token="secret")
        d = source.to_dict()

        self.assertTrue(d["token"])  # Just indicates token exists
        self.assertNotIn("secret", str(d))


class ValidateShardingTest(absltest.TestCase):
    """Tests for validate_sharding_for_model function."""

    def test_valid_sharding(self) -> None:
        """Test validation passes for valid sharding."""
        model = SimpleModel()
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["layer1"],
            }
        )

        errors = validate_sharding_for_model(model, mapping)

        self.assertEqual(errors, [])

    def test_missing_modules(self) -> None:
        """Test validation catches missing modules."""
        model = SimpleModel()
        mapping = StageMapping.from_dict(
            {
                0: ["layer0"],
                1: ["missing"],
            }
        )

        errors = validate_sharding_for_model(model, mapping)

        self.assertGreater(len(errors), 0)

    def test_tp_without_spec(self) -> None:
        """Test validation requires spec for TP > 1."""
        model = SimpleModel()
        mapping = StageMapping.from_dict(
            {
                0: ["layer0", "layer1"],
            }
        )

        errors = validate_sharding_for_model(model, mapping, tp_degree=2)

        self.assertTrue(any("TensorParallelSpec" in e for e in errors))


class ModelConfigTest(absltest.TestCase):
    """Tests for ModelConfig dataclass."""

    def test_create_config(self) -> None:
        """Test basic creation."""
        config = ModelConfig(
            num_layers=32,
            hidden_size=4096,
            num_attention_heads=32,
        )
        self.assertEqual(config.num_layers, 32)
        self.assertEqual(config.hidden_size, 4096)

    def test_to_dict(self) -> None:
        """Test serialization."""
        config = ModelConfig(num_layers=12)
        d = config.to_dict()
        self.assertEqual(d["num_layers"], 12)
        self.assertEqual(d["model_type"], "unknown")


if __name__ == "__main__":
    absltest.main()
