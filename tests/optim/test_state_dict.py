"""Tests for optimizer state management."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.optim.state_dict import (
    STATE_DICT_VERSION,
    DistributedOptimizerState,
    OptimizerStateMetadata,
    build_param_id_mapping,
    estimate_optimizer_state_size,
    extract_state_dict,
    restore_state_dict,
)


class OptimizerStateMetadataTest(absltest.TestCase):
    """Tests for OptimizerStateMetadata dataclass."""

    def test_default_values(self) -> None:
        """Test default values."""
        meta = OptimizerStateMetadata()
        self.assertEqual(meta.version, STATE_DICT_VERSION)
        self.assertEqual(meta.step_count, 0)
        self.assertIsNone(meta.grad_clip)

    def test_to_dict(self) -> None:
        """Test serialization."""
        meta = OptimizerStateMetadata(
            step_count=100,
            grad_clip=1.0,
            grad_clip_type="norm",
            sync_frequency=4,
        )
        d = meta.to_dict()
        self.assertEqual(d["step_count"], 100)
        self.assertEqual(d["grad_clip"], 1.0)
        self.assertEqual(d["sync_frequency"], 4)

    def test_from_dict(self) -> None:
        """Test deserialization."""
        d = {
            "version": "1.0",
            "step_count": 50,
            "grad_clip": 0.5,
            "grad_clip_type": "value",
            "sync_frequency": 2,
            "param_count": 10,
        }
        meta = OptimizerStateMetadata.from_dict(d)
        self.assertEqual(meta.step_count, 50)
        self.assertEqual(meta.grad_clip, 0.5)
        self.assertEqual(meta.grad_clip_type, "value")

    def test_from_dict_with_defaults(self) -> None:
        """Test deserialization with missing keys uses defaults."""
        meta = OptimizerStateMetadata.from_dict({})
        self.assertEqual(meta.version, STATE_DICT_VERSION)
        self.assertEqual(meta.step_count, 0)


class DistributedOptimizerStateTest(absltest.TestCase):
    """Tests for DistributedOptimizerState dataclass."""

    def test_to_dict(self) -> None:
        """Test serialization."""
        state = DistributedOptimizerState(
            base_optimizer_state={"state": {}, "param_groups": []},
            metadata=OptimizerStateMetadata(step_count=10),
            param_id_mapping={"weight": 0, "bias": 1},
        )
        d = state.to_dict()
        self.assertIn("base_optimizer_state", d)
        self.assertIn("metadata", d)
        self.assertIn("param_id_mapping", d)
        self.assertEqual(d["param_id_mapping"]["weight"], 0)

    def test_from_dict(self) -> None:
        """Test deserialization."""
        d = {
            "base_optimizer_state": {"state": {}, "param_groups": []},
            "metadata": {"step_count": 20},
            "param_id_mapping": {"w": 0},
        }
        state = DistributedOptimizerState.from_dict(d)
        self.assertEqual(state.metadata.step_count, 20)
        self.assertEqual(state.param_id_mapping["w"], 0)


class BuildParamIdMappingTest(absltest.TestCase):
    """Tests for build_param_id_mapping function."""

    def test_simple_model(self) -> None:
        """Test with simple model."""
        model = nn.Linear(10, 5)
        mapping = build_param_id_mapping(model)

        self.assertEqual(len(mapping), 2)
        self.assertIn("weight", mapping)
        self.assertIn("bias", mapping)
        self.assertEqual(mapping["weight"], 0)
        self.assertEqual(mapping["bias"], 1)

    def test_sequential_model(self) -> None:
        """Test with Sequential model."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        )
        mapping = build_param_id_mapping(model)

        self.assertEqual(len(mapping), 4)
        self.assertIn("0.weight", mapping)
        self.assertIn("0.bias", mapping)
        self.assertIn("2.weight", mapping)
        self.assertIn("2.bias", mapping)


class EstimateOptimizerStateSizeTest(absltest.TestCase):
    """Tests for estimate_optimizer_state_size function."""

    def test_adam_optimizer(self) -> None:
        """Test size estimation with Adam (has exp_avg and exp_avg_sq)."""
        model = nn.Linear(100, 50)
        optimizer = torch.optim.Adam(model.parameters())

        # Run a step to populate state
        x = torch.randn(4, 100)
        y = model(x)
        y.sum().backward()
        optimizer.step()

        size = estimate_optimizer_state_size(optimizer)

        # Adam stores exp_avg and exp_avg_sq for each param (weight and bias)
        # weight: 100*50 = 5000 elements, bias: 50 elements
        # 2 state tensors (exp_avg, exp_avg_sq) * (5000 + 50) * 4 bytes
        expected_min = 2 * (5000 + 50) * 4
        self.assertGreater(size, expected_min * 0.9)

    def test_sgd_optimizer(self) -> None:
        """Test size estimation with SGD (no momentum = no state)."""
        model = nn.Linear(100, 50)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        # Run a step
        x = torch.randn(4, 100)
        y = model(x)
        y.sum().backward()
        optimizer.step()

        size = estimate_optimizer_state_size(optimizer)

        # SGD without momentum has no state
        self.assertEqual(size, 0)

    def test_sgd_with_momentum(self) -> None:
        """Test size estimation with SGD with momentum."""
        model = nn.Linear(100, 50)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

        # Run a step to populate momentum buffers
        x = torch.randn(4, 100)
        y = model(x)
        y.sum().backward()
        optimizer.step()

        size = estimate_optimizer_state_size(optimizer)

        # SGD with momentum stores momentum buffer for each param
        expected_min = (100 * 50 + 50) * 4
        self.assertGreater(size, expected_min * 0.9)


class ExtractAndRestoreStateDictTest(absltest.TestCase):
    """Tests for extract_state_dict and restore_state_dict functions."""

    def test_roundtrip(self) -> None:
        """Test saving and loading state dict."""
        model = nn.Linear(10, 5)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Train a few steps
        for _ in range(3):
            x = torch.randn(4, 10)
            y = model(x)
            y.sum().backward()
            optimizer.step()
            optimizer.zero_grad()

        # Extract state
        metadata = OptimizerStateMetadata(
            step_count=3,
            grad_clip=1.0,
            sync_frequency=1,
        )
        state_dict = extract_state_dict(optimizer, model, metadata)

        # Create new model and optimizer
        model2 = nn.Linear(10, 5)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.001)

        # Restore state
        restored_meta = restore_state_dict(optimizer2, state_dict, model2)

        # Verify
        self.assertEqual(restored_meta.step_count, 3)
        self.assertEqual(restored_meta.grad_clip, 1.0)

        # Check optimizer state was restored
        orig_state = optimizer.state_dict()
        restored_state = optimizer2.state_dict()
        self.assertEqual(
            len(orig_state["state"]),
            len(restored_state["state"]),
        )

    def test_strict_parameter_mismatch(self) -> None:
        """Test that strict mode catches parameter mismatches."""
        model1 = nn.Linear(10, 5)
        optimizer1 = torch.optim.Adam(model1.parameters())

        x = torch.randn(4, 10)
        y = model1(x)
        y.sum().backward()
        optimizer1.step()

        state_dict = extract_state_dict(
            optimizer1,
            model1,
            OptimizerStateMetadata(),
        )

        # Different model structure
        model2 = nn.Sequential(nn.Linear(10, 10), nn.Linear(10, 5))
        optimizer2 = torch.optim.Adam(model2.parameters())

        with self.assertRaises(ValueError) as cm:
            restore_state_dict(optimizer2, state_dict, model2, strict=True)
        self.assertIn("mismatch", str(cm.exception).lower())


if __name__ == "__main__":
    absltest.main()

