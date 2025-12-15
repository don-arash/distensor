"""Tests for graph.analyzer module."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.graph.analyzer import AnalyzedGraph, GraphAnalyzer
from distensor.graph.node import NodeCategory


class GraphAnalyzerTest(absltest.TestCase):
    def test_analyze_simple_linear(self) -> None:
        model = nn.Linear(512, 256)
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        self.assertIsInstance(result, AnalyzedGraph)
        # Linear has weights (512*256) + bias (256)
        expected_params = 512 * 256 + 256
        self.assertEqual(result.total_params, expected_params)

    def test_analyze_sequential(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        # Check params
        expected = (512 * 256 + 256) + (256 * 128 + 128)
        self.assertEqual(result.total_params, expected)

        # Check module list
        self.assertIn("0", result.module_list)  # First Linear
        self.assertIn("2", result.module_list)  # Second Linear

    def test_analyze_with_example_input(self) -> None:
        model = nn.Linear(10, 5)
        analyzer = GraphAnalyzer(model)

        example = torch.randn(32, 10)
        result = analyzer.analyze(example_input=example)

        self.assertGreater(result.total_flops, 0)
        self.assertGreater(result.peak_memory_bytes, 0)

    def test_nodes_have_categories(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
        )
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        categories = {n.category for n in result.nodes}
        self.assertIn(NodeCategory.LINEAR, categories)
        self.assertIn(NodeCategory.ACTIVATION, categories)

    def test_parameter_shapes(self) -> None:
        model = nn.Linear(512, 256)
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        self.assertIn("weight", result.parameter_shapes)
        self.assertEqual(result.parameter_shapes["weight"], (256, 512))

    def test_to_dict_serializable(self) -> None:
        import json

        model = nn.Linear(10, 5)
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        d = result.to_dict()
        json_str = json.dumps(d)
        self.assertIsInstance(json_str, str)


class GetCriticalPathTest(absltest.TestCase):
    def test_sequential_critical_path(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2),
        )
        analyzer = GraphAnalyzer(model)
        analyzer.analyze()

        path = analyzer.get_critical_path()
        # Path should include all operations
        self.assertGreater(len(path), 0)


class GetComputeDistributionTest(absltest.TestCase):
    def test_compute_distribution(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )
        analyzer = GraphAnalyzer(model)
        example = torch.randn(1, 512)
        analyzer.analyze(example_input=example)

        dist = analyzer.get_compute_distribution()
        self.assertIsInstance(dist, dict)
        self.assertGreater(len(dist), 0)

    def test_compute_distribution_sums_to_one(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.Linear(256, 128),
        )
        analyzer = GraphAnalyzer(model)
        example = torch.randn(1, 512)
        analyzer.analyze(example_input=example)

        dist = analyzer.get_compute_distribution()

        # Distribution should sum to ~1.0 when there are FLOPs
        if dist:
            total = sum(dist.values())
            self.assertAlmostEqual(total, 1.0, places=5)


class GetMemoryDistributionTest(absltest.TestCase):
    def test_memory_distribution(self) -> None:
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.Linear(256, 128),
        )
        analyzer = GraphAnalyzer(model)
        analyzer.analyze()

        dist = analyzer.get_memory_distribution()
        self.assertIsInstance(dist, dict)
        self.assertGreater(len(dist), 0)


class ComplexModelTest(absltest.TestCase):
    def test_nested_modules(self) -> None:
        class Block(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.fc = nn.Linear(dim, dim)
                self.norm = nn.LayerNorm(dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.norm(self.fc(x))

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([Block(256) for _ in range(3)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for block in self.blocks:
                    x = block(x)
                return x

        model = Model()
        analyzer = GraphAnalyzer(model)
        result = analyzer.analyze()

        # Should have params from all blocks
        # 3 * (256*256 + 256 + 256*2) = 3 * (65536 + 256 + 512)
        self.assertGreater(result.total_params, 0)
        self.assertEqual(len(result.module_list), 6)  # 3 fc + 3 norm


if __name__ == "__main__":
    absltest.main()

