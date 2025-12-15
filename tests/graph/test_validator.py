"""Tests for graph.validator module."""

import torch.nn as nn
from absl.testing import absltest

from distensor.graph.analyzer import GraphAnalyzer
from distensor.graph.types import (
    ShardDimension,
    StageDefinition,
    StageMapping,
    TensorParallelSpec,
    TensorShardSpec,
)
from distensor.graph.validator import (
    ValidationError,
    detect_tied_weights,
    validate_stage_mapping,
    validate_tensor_spec,
)


class ValidateStageMappingTest(absltest.TestCase):
    def test_valid_mapping(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2),
        )
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        mapping = StageMapping(
            stages=(
                StageDefinition(
                    stage_id=0,
                    layer_names=tuple(graph.module_list),
                ),
            )
        )

        errors = validate_stage_mapping(graph, mapping)
        self.assertEqual(len(errors), 0)

    def test_missing_module(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.Linear(5, 2),
        )
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        # Only assign first module
        mapping = StageMapping(
            stages=(
                StageDefinition(
                    stage_id=0,
                    layer_names=("0",),  # Only first linear
                ),
            )
        )

        errors = validate_stage_mapping(graph, mapping)
        # Should have error for missing module "1"
        self.assertGreater(len(errors), 0)
        self.assertTrue(any("not assigned" in e.message for e in errors))

    def test_duplicate_module(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.Linear(5, 2),
        )
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        mapping = StageMapping(
            stages=(
                StageDefinition(stage_id=0, layer_names=("0", "1")),
                StageDefinition(stage_id=1, layer_names=("1",)),  # Duplicate!
            )
        )

        errors = validate_stage_mapping(graph, mapping)
        self.assertTrue(any("multiple stages" in e.message for e in errors))

    def test_non_contiguous_stage_ids(self) -> None:
        model = nn.Linear(10, 5)
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        mapping = StageMapping(
            stages=(
                StageDefinition(stage_id=0, layer_names=tuple(graph.module_list[:1])),
                StageDefinition(stage_id=2, layer_names=tuple(graph.module_list[1:])),  # Skip 1!
            )
        )

        errors = validate_stage_mapping(graph, mapping)
        self.assertTrue(any("contiguous" in e.message for e in errors))


class ValidateTensorSpecTest(absltest.TestCase):
    def test_valid_spec(self) -> None:
        model = nn.Linear(256, 128)
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        spec = TensorParallelSpec(
            shard_specs=(
                TensorShardSpec(
                    layer_name="",  # Match any module
                    param_name="weight",
                    shard_dim=ShardDimension.ROW,
                    num_shards=2,
                ),
            )
        )

        errors = validate_tensor_spec(graph, spec)
        # 128 is divisible by 2, should be valid
        self.assertEqual(len(errors), 0)

    def test_non_divisible_shards(self) -> None:
        model = nn.Linear(100, 50)
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        spec = TensorParallelSpec(
            shard_specs=(
                TensorShardSpec(
                    layer_name="*",
                    param_name="weight",
                    shard_dim=ShardDimension.ROW,
                    num_shards=3,  # 50 not divisible by 3
                ),
            )
        )

        errors = validate_tensor_spec(graph, spec)
        self.assertTrue(any("divisible" in e.message for e in errors))

    def test_no_matching_params(self) -> None:
        model = nn.Linear(10, 5)
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        spec = TensorParallelSpec(
            shard_specs=(
                TensorShardSpec(
                    layer_name="nonexistent",
                    param_name="weight",
                    shard_dim=ShardDimension.ROW,
                    num_shards=2,
                ),
            )
        )

        errors = validate_tensor_spec(graph, spec)
        self.assertTrue(any("No parameters match" in e.message for e in errors))


class DetectTiedWeightsTest(absltest.TestCase):
    def test_no_tied_weights(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.Linear(5, 2),
        )
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        tied = detect_tied_weights(graph)
        self.assertEqual(len(tied), 0)

    def test_detects_potential_ties(self) -> None:
        # Create a model with embed-like and output-like layers
        # of same shape (simulating tied embeddings)
        class TiedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(1000, 256)
                self.lm_head = nn.Linear(256, 1000, bias=False)

            def forward(self, x):
                return self.lm_head(self.embed(x).mean(dim=1))

        model = TiedModel()
        analyzer = GraphAnalyzer(model)
        graph = analyzer.analyze()

        tied = detect_tied_weights(graph)
        # Should detect embed.weight and lm_head.weight as potentially tied
        # (They have shapes (1000, 256) and (1000, 256))
        self.assertGreater(len(tied), 0)


class ValidationErrorTest(absltest.TestCase):
    def test_to_dict(self) -> None:
        error = ValidationError(
            message="Test error",
            location="test_module",
            suggestion="Fix it",
        )

        d = error.to_dict()
        self.assertEqual(d["message"], "Test error")
        self.assertEqual(d["location"], "test_module")
        self.assertEqual(d["suggestion"], "Fix it")

    def test_without_suggestion(self) -> None:
        error = ValidationError(
            message="Test error",
            location="test_module",
        )

        d = error.to_dict()
        self.assertIsNone(d["suggestion"])


if __name__ == "__main__":
    absltest.main()

