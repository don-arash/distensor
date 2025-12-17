"""Tests for TensorParallelSpec, Shard, and Replicate classes."""

from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import Replicate, Shard, TensorParallelSpec


class ShardTest(absltest.TestCase):
    """Tests for Shard class."""

    def test_create_shard(self) -> None:
        """Test basic shard creation."""
        shard = Shard(dim=0)
        self.assertEqual(shard.dim, 0)

    def test_shard_column(self) -> None:
        """Test shard along column dimension."""
        shard = Shard(dim=1)
        self.assertEqual(shard.dim, 1)

    def test_negative_dim_raises(self) -> None:
        """Test that negative dimension raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            Shard(dim=-1)
        self.assertIn("non-negative", str(cm.exception))

    def test_to_dict(self) -> None:
        """Test serialization."""
        shard = Shard(dim=0)
        d = shard.to_dict()
        self.assertEqual(d, {"type": "shard", "dim": 0})


class ReplicateTest(absltest.TestCase):
    """Tests for Replicate class."""

    def test_create_replicate(self) -> None:
        """Test basic replicate creation."""
        rep = Replicate()
        self.assertIsNotNone(rep)

    def test_to_dict(self) -> None:
        """Test serialization."""
        rep = Replicate()
        d = rep.to_dict()
        self.assertEqual(d, {"type": "replicate"})


class TensorParallelSpecTest(absltest.TestCase):
    """Tests for TensorParallelSpec class."""

    def test_create_basic(self) -> None:
        """Test basic creation."""
        spec = TensorParallelSpec(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
                "layers.*.o_proj.weight": Shard(dim=1),
            }
        )
        self.assertEqual(spec.num_specs, 2)

    def test_empty_spec_raises(self) -> None:
        """Test that empty spec raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            TensorParallelSpec({})
        self.assertIn("at least one spec", str(cm.exception))

    def test_invalid_spec_type_raises(self) -> None:
        """Test that invalid spec type raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            TensorParallelSpec({"pattern": "not_a_spec"})  # type: ignore
        self.assertIn("Invalid spec type", str(cm.exception))

    def test_from_dict(self) -> None:
        """Test from_dict factory method."""
        spec = TensorParallelSpec.from_dict(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
            }
        )
        self.assertEqual(spec.num_specs, 1)

    def test_get_spec_for_param_exact_match(self) -> None:
        """Test exact pattern matching."""
        spec = TensorParallelSpec(
            {
                "layers.0.q_proj.weight": Shard(dim=0),
            }
        )
        result = spec.get_spec_for_param("layers.0.q_proj.weight")
        self.assertIsInstance(result, Shard)
        self.assertEqual(result.dim, 0)

    def test_get_spec_for_param_wildcard(self) -> None:
        """Test wildcard pattern matching."""
        spec = TensorParallelSpec(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
            }
        )
        result = spec.get_spec_for_param("layers.5.q_proj.weight")
        self.assertIsInstance(result, Shard)
        self.assertEqual(result.dim, 0)

    def test_get_spec_for_param_no_match(self) -> None:
        """Test no match returns None."""
        spec = TensorParallelSpec(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
            }
        )
        result = spec.get_spec_for_param("embed.weight")
        self.assertIsNone(result)

    def test_get_matching_params(self) -> None:
        """Test getting all matching params."""
        spec = TensorParallelSpec(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
                "layers.*.input_layernorm.weight": Replicate(),
            }
        )
        param_names = [
            "layers.0.q_proj.weight",
            "layers.1.q_proj.weight",
            "layers.0.input_layernorm.weight",
            "embed.weight",
        ]
        matches = spec.get_matching_params(param_names)
        self.assertEqual(len(matches), 3)
        self.assertIn("layers.0.q_proj.weight", matches)
        self.assertIn("layers.1.q_proj.weight", matches)
        self.assertNotIn("embed.weight", matches)

    def test_validate_against_params_valid(self) -> None:
        """Test validation passes for valid config."""
        spec = TensorParallelSpec(
            {
                "layers.*.q_proj.weight": Shard(dim=0),
            }
        )
        param_shapes = {
            "layers.0.q_proj.weight": (512, 256),
            "layers.1.q_proj.weight": (512, 256),
        }
        errors = spec.validate_against_params(param_shapes, tp_degree=2)
        self.assertEqual(errors, [])

    def test_validate_no_matching_pattern(self) -> None:
        """Test validation catches pattern with no matches."""
        spec = TensorParallelSpec(
            {
                "nonexistent.*.weight": Shard(dim=0),
            }
        )
        param_shapes = {
            "layers.0.q_proj.weight": (512, 256),
        }
        errors = spec.validate_against_params(param_shapes, tp_degree=2)
        self.assertTrue(any("matches no parameters" in e for e in errors))

    def test_validate_invalid_shard_dim(self) -> None:
        """Test validation catches invalid shard dimension."""
        spec = TensorParallelSpec(
            {
                "layers.*.weight": Shard(dim=5),  # Too high
            }
        )
        param_shapes = {
            "layers.0.weight": (512, 256),  # Only 2 dims
        }
        errors = spec.validate_against_params(param_shapes, tp_degree=2)
        self.assertTrue(any("invalid" in e.lower() for e in errors))

    def test_validate_not_divisible(self) -> None:
        """Test validation catches non-divisible dimensions."""
        spec = TensorParallelSpec(
            {
                "layers.*.weight": Shard(dim=0),
            }
        )
        param_shapes = {
            "layers.0.weight": (513, 256),  # 513 not divisible by 4
        }
        errors = spec.validate_against_params(param_shapes, tp_degree=4)
        self.assertTrue(any("not divisible" in e for e in errors))

    def test_patterns_property(self) -> None:
        """Test patterns property."""
        spec = TensorParallelSpec(
            {
                "a.*.weight": Shard(dim=0),
                "b.*.weight": Shard(dim=1),
            }
        )
        self.assertEqual(set(spec.patterns), {"a.*.weight", "b.*.weight"})

    def test_to_dict(self) -> None:
        """Test serialization."""
        spec = TensorParallelSpec(
            {
                "layers.*.weight": Shard(dim=0),
            }
        )
        d = spec.to_dict()
        self.assertEqual(d["num_specs"], 1)
        self.assertIn("layers.*.weight", d["specs"])


if __name__ == "__main__":
    absltest.main()
