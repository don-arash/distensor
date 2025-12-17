"""Tests for StageMapping class."""

from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import StageMapping


class StageMappingCreationTest(absltest.TestCase):
    """Tests for creating StageMapping instances."""

    def test_from_dict_basic(self) -> None:
        """Test basic creation from dict."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layer.0"],
                1: ["layer.1", "head"],
            }
        )
        self.assertEqual(mapping.num_stages, 2)
        self.assertEqual(mapping.stages[0], ("embed", "layer.0"))
        self.assertEqual(mapping.stages[1], ("layer.1", "head"))

    def test_from_dict_with_range_syntax(self) -> None:
        """Test range syntax expansion."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0:4"],
                1: ["layers.4:8"],
            }
        )
        self.assertEqual(mapping.num_stages, 2)
        self.assertEqual(
            mapping.stages[0],
            ("embed", "layers.0", "layers.1", "layers.2", "layers.3"),
        )
        self.assertEqual(
            mapping.stages[1],
            ("layers.4", "layers.5", "layers.6", "layers.7"),
        )

    def test_from_ranges_alias(self) -> None:
        """Test from_ranges is alias for from_dict."""
        mapping = StageMapping.from_ranges(
            {
                0: ["layers.0:2"],
                1: ["layers.2:4"],
            }
        )
        self.assertEqual(mapping.num_stages, 2)

    def test_from_module_list(self) -> None:
        """Test creation from list of module lists."""
        mapping = StageMapping.from_module_list(
            [
                ["embed", "layer.0"],
                ["layer.1", "head"],
            ]
        )
        self.assertEqual(mapping.num_stages, 2)
        self.assertEqual(mapping.stages[0], ("embed", "layer.0"))
        self.assertEqual(mapping.stages[1], ("layer.1", "head"))

    def test_from_module_list_with_ranges(self) -> None:
        """Test from_module_list expands range syntax."""
        mapping = StageMapping.from_module_list(
            [
                ["layers.0:2"],
                ["layers.2:4"],
            ]
        )
        self.assertEqual(mapping.stages[0], ("layers.0", "layers.1"))
        self.assertEqual(mapping.stages[1], ("layers.2", "layers.3"))


class StageMappingValidationTest(absltest.TestCase):
    """Tests for StageMapping validation."""

    def test_empty_mapping_raises(self) -> None:
        """Test that empty mapping raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            StageMapping(stages={})
        self.assertIn("at least one stage", str(cm.exception))

    def test_non_contiguous_stages_raises(self) -> None:
        """Test that non-contiguous stage IDs raise error."""
        with self.assertRaises(ConfigurationError) as cm:
            StageMapping.from_dict(
                {
                    0: ["embed"],
                    2: ["head"],  # Missing stage 1
                }
            )
        self.assertIn("contiguous", str(cm.exception))

    def test_empty_stage_raises(self) -> None:
        """Test that empty stage raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            StageMapping.from_dict(
                {
                    0: ["embed"],
                    1: [],
                }
            )
        self.assertIn("no modules", str(cm.exception))

    def test_invalid_range_syntax_raises(self) -> None:
        """Test that invalid range syntax raises error."""
        with self.assertRaises(ConfigurationError) as cm:
            StageMapping.from_dict(
                {
                    0: ["layers.8:4"],  # start > end
                }
            )
        self.assertIn("start", str(cm.exception).lower())


class StageMappingMethodsTest(absltest.TestCase):
    """Tests for StageMapping methods."""

    def test_get_stage_for_module(self) -> None:
        """Test finding stage for a module."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0"],
                1: ["layers.1", "head"],
            }
        )
        self.assertEqual(mapping.get_stage_for_module("embed"), 0)
        self.assertEqual(mapping.get_stage_for_module("layers.0"), 0)
        self.assertEqual(mapping.get_stage_for_module("layers.1"), 1)
        self.assertEqual(mapping.get_stage_for_module("head"), 1)
        self.assertIsNone(mapping.get_stage_for_module("unknown"))

    def test_get_modules_for_stage(self) -> None:
        """Test getting modules for a stage."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0"],
                1: ["layers.1", "head"],
            }
        )
        self.assertEqual(mapping.get_modules_for_stage(0), ("embed", "layers.0"))
        self.assertEqual(mapping.get_modules_for_stage(1), ("layers.1", "head"))

    def test_get_modules_for_invalid_stage_raises(self) -> None:
        """Test that invalid stage ID raises error."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed"],
                1: ["head"],
            }
        )
        with self.assertRaises(ConfigurationError) as cm:
            mapping.get_modules_for_stage(5)
        self.assertIn("Invalid stage ID", str(cm.exception))

    def test_all_modules(self) -> None:
        """Test getting all modules in order."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0"],
                1: ["layers.1", "head"],
            }
        )
        self.assertEqual(mapping.all_modules, ["embed", "layers.0", "layers.1", "head"])

    def test_validate_against_modules(self) -> None:
        """Test validation against model modules."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0"],
                1: ["layers.1", "head"],
            }
        )
        model_modules = {"embed", "layers.0", "layers.1", "head"}
        errors = mapping.validate_against_modules(model_modules)
        self.assertEqual(errors, [])

    def test_validate_missing_modules(self) -> None:
        """Test validation catches missing modules."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed"],
                1: ["head"],
            }
        )
        model_modules = {"embed", "layers.0", "head"}
        errors = mapping.validate_against_modules(model_modules)
        self.assertTrue(any("not assigned" in e for e in errors))

    def test_validate_extra_modules(self) -> None:
        """Test validation catches extra modules in mapping."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed", "extra"],
                1: ["head"],
            }
        )
        model_modules = {"embed", "head"}
        errors = mapping.validate_against_modules(model_modules)
        self.assertTrue(any("not found in model" in e for e in errors))

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        mapping = StageMapping.from_dict(
            {
                0: ["embed"],
                1: ["head"],
            }
        )
        d = mapping.to_dict()
        self.assertEqual(d["num_stages"], 2)
        self.assertIn("0", d["stages"])
        self.assertEqual(d["stages"]["0"], ["embed"])


if __name__ == "__main__":
    absltest.main()
