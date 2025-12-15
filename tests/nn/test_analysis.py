"""Tests for model analysis module."""

import torch.nn as nn
from absl.testing import absltest

from distensor.nn import Analysis, StageMapping, analyze_model


class SimpleModel(nn.Module):
    """Simple test model."""

    def __init__(self) -> None:
        super().__init__()
        self.layer0 = nn.Linear(64, 64)
        self.layer1 = nn.Linear(64, 64)

    def forward(self, x):
        return self.layer1(self.layer0(x))


class AnalysisDataclassTest(absltest.TestCase):
    """Tests for Analysis dataclass."""

    def test_create_analysis(self) -> None:
        """Test basic Analysis creation."""
        analysis = Analysis(
            memory_per_stage={0: 1.5, 1: 1.5},
            compute_per_stage={0: 1000, 1: 1000},
            params_per_stage={0: 100, 1: 100},
            balance_score=1.0,
            estimated_bubble_fraction=0.25,
        )
        self.assertEqual(analysis.balance_score, 1.0)
        self.assertEqual(analysis.memory_per_stage[0], 1.5)

    def test_to_dict(self) -> None:
        """Test serialization."""
        analysis = Analysis(
            memory_per_stage={0: 1.0},
            balance_score=0.9,
        )
        d = analysis.to_dict()
        self.assertEqual(d["balance_score"], 0.9)
        self.assertIn("0", d["memory_per_stage"])

    def test_summary(self) -> None:
        """Test summary generation."""
        analysis = Analysis(
            memory_per_stage={0: 8.0, 1: 7.5},
            compute_per_stage={0: 1_000_000_000, 1: 900_000_000},
            params_per_stage={0: 1_000_000, 1: 900_000},
            balance_score=0.9,
            estimated_bubble_fraction=0.25,
            warnings=["Stage 0 has 10% more compute than average"],
        )
        summary = analysis.summary()

        self.assertIn("Model Analysis", summary)
        self.assertIn("Stage 0", summary)
        self.assertIn("Balance Score", summary)
        self.assertIn("Warnings", summary)


class AnalyzeModelTest(absltest.TestCase):
    """Tests for analyze_model function."""

    def test_analyze_simple_model(self) -> None:
        """Test analyzing a simple model."""
        model = SimpleModel()
        mapping = StageMapping.from_dict({
            0: ["layer0"],
            1: ["layer1"],
        })

        analysis = analyze_model(model, mapping)

        self.assertIn(0, analysis.memory_per_stage)
        self.assertIn(1, analysis.memory_per_stage)
        self.assertGreater(analysis.balance_score, 0)
        self.assertLessEqual(analysis.balance_score, 1.0)

    def test_analyze_with_imbalanced_stages(self) -> None:
        """Test that imbalanced stages have different param counts."""

        class ImbalancedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.small = nn.Linear(10, 10)  # 110 params
                self.large = nn.Linear(100, 100)  # 10100 params

            def forward(self, x):
                return self.large(self.small(x))

        model = ImbalancedModel()
        mapping = StageMapping.from_dict({
            0: ["small"],
            1: ["large"],
        })

        analysis = analyze_model(model, mapping)

        # Params should be very different between stages
        # small has ~110 params, large has ~10100 params
        self.assertGreater(analysis.params_per_stage[1], analysis.params_per_stage[0] * 10)

    def test_bubble_fraction_single_stage(self) -> None:
        """Test bubble fraction is 0 for single stage."""
        model = SimpleModel()
        mapping = StageMapping.from_dict({
            0: ["layer0", "layer1"],
        })

        analysis = analyze_model(model, mapping)

        self.assertEqual(analysis.estimated_bubble_fraction, 0.0)

    def test_bubble_fraction_multiple_stages(self) -> None:
        """Test bubble fraction > 0 for multiple stages."""
        model = SimpleModel()
        mapping = StageMapping.from_dict({
            0: ["layer0"],
            1: ["layer1"],
        })

        analysis = analyze_model(model, mapping)

        self.assertGreater(analysis.estimated_bubble_fraction, 0)


if __name__ == "__main__":
    absltest.main()

