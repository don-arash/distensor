"""Tests for graph.visualization module."""

from __future__ import annotations

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.graph import GraphAnalyzer, generate_graph_dot, generate_graph_mermaid
from distensor.nn.sharding import Shard, ShardingSpec, StageMapping


class GenerateGraphDotTest(absltest.TestCase):
    def test_basic_sequential(self) -> None:
        """Test DOT generation for a simple sequential model."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        dot = generate_graph_dot(analyzed)

        # Check basic structure
        self.assertIn("digraph analyzed_graph {", dot)
        self.assertIn("rankdir=TB;", dot)
        self.assertIn("}", dot)

        # Check nodes exist
        self.assertIn("linear", dot.lower())
        self.assertIn("activation", dot.lower())

        # Check FLOPs appear
        self.assertIn("FLOPs", dot)

    def test_with_stage_mapping(self) -> None:
        """Test DOT generation with pipeline stage mapping."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        stage_mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2"]})

        dot = generate_graph_dot(analyzed, stage_mapping=stage_mapping)

        # Check stage subgraphs exist
        self.assertIn("cluster_stage0", dot)
        self.assertIn("cluster_stage1", dot)
        self.assertIn("PP Stage 0", dot)
        self.assertIn("PP Stage 1", dot)

    def test_with_tp_spec(self) -> None:
        """Test DOT generation with tensor parallel sharding spec."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        tp_spec = ShardingSpec.from_dict(
            {
                "0.weight": Shard(dim=0),
                "2.weight": Shard(dim=1),
            }
        )

        dot = generate_graph_dot(analyzed, tp_spec=tp_spec)

        # Check sharding annotations appear
        self.assertIn("TP:", dot)
        self.assertIn("col", dot)  # dim=0 is column parallel
        self.assertIn("row", dot)  # dim=1 is row parallel

    def test_with_shapes(self) -> None:
        """Test DOT generation with shape information."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        example_input = torch.randn(1, 512)
        analyzed = analyzer.analyze(example_input=example_input)

        dot = generate_graph_dot(analyzed, show_shapes=True)

        # Check output shapes appear
        self.assertIn("out:", dot)

    def test_without_optional_info(self) -> None:
        """Test DOT generation with disabled optional info."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        dot = generate_graph_dot(
            analyzed,
            show_shapes=False,
            show_flops=False,
            show_memory=False,
        )

        # Should still have nodes but minimal info
        self.assertIn("digraph", dot)
        self.assertIn("linear", dot.lower())
        # Should NOT have detailed metrics
        self.assertNotIn("out:", dot)

    def test_legend_present(self) -> None:
        """Test that legend is included in DOT output."""
        model = nn.Linear(10, 5)
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        dot = generate_graph_dot(analyzed)

        self.assertIn("cluster_legend", dot)
        self.assertIn("Legend", dot)

    def test_edges_present(self) -> None:
        """Test that edges are generated between nodes."""
        model = nn.Sequential(
            nn.Linear(10, 10),
            nn.Linear(10, 5),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        dot = generate_graph_dot(analyzed)

        # Check edges exist (indicated by ->)
        self.assertIn("->", dot)

    def test_stage_boundary_edges(self) -> None:
        """Test that stage boundary edges are highlighted."""
        model = nn.Sequential(
            nn.Linear(10, 10),
            nn.Linear(10, 5),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        stage_mapping = StageMapping.from_dict({0: ["0"], 1: ["1"]})

        dot = generate_graph_dot(analyzed, stage_mapping=stage_mapping)

        # Check stage boundary edge annotation
        self.assertIn("PP", dot)


class GenerateGraphMermaidTest(absltest.TestCase):
    def test_basic_sequential(self) -> None:
        """Test Mermaid generation for a simple sequential model."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        mermaid = generate_graph_mermaid(analyzed)

        # Check basic structure
        self.assertIn("```mermaid", mermaid)
        self.assertIn("flowchart TB", mermaid)
        self.assertIn("```", mermaid)

    def test_with_stage_mapping(self) -> None:
        """Test Mermaid generation with pipeline stage mapping."""
        model = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        stage_mapping = StageMapping.from_dict({0: ["0", "1"], 1: ["2"]})

        mermaid = generate_graph_mermaid(analyzed, stage_mapping=stage_mapping)

        # Check stage subgraphs
        self.assertIn("Stage0", mermaid)
        self.assertIn("Stage1", mermaid)
        self.assertIn("PP Stage", mermaid)

    def test_edges_present(self) -> None:
        """Test that edges are generated in Mermaid output."""
        model = nn.Sequential(
            nn.Linear(10, 10),
            nn.Linear(10, 5),
        )
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        mermaid = generate_graph_mermaid(analyzed)

        # Check edges exist
        self.assertIn("-->", mermaid)

    def test_flops_toggle(self) -> None:
        """Test that FLOPs can be toggled."""
        model = nn.Linear(100, 50)
        analyzer = GraphAnalyzer(model)
        analyzed = analyzer.analyze()

        with_flops = generate_graph_mermaid(analyzed, show_flops=True)

        # With FLOPs should have FLOPs info
        self.assertIn("FLOPs", with_flops)


if __name__ == "__main__":
    absltest.main()
