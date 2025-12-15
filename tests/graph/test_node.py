"""Tests for graph.node module."""

import torch.nn as nn
from absl.testing import absltest

from distensor.graph.node import NodeCategory, NodeInfo, classify_node
from distensor.graph.tracer import trace_model


class NodeCategoryTest(absltest.TestCase):
    def test_enum_values(self) -> None:
        self.assertEqual(NodeCategory.LINEAR.value, "linear")
        self.assertEqual(NodeCategory.ATTENTION.value, "attention")
        self.assertEqual(NodeCategory.EMBEDDING.value, "embedding")
        self.assertEqual(NodeCategory.NORM.value, "norm")
        self.assertEqual(NodeCategory.ACTIVATION.value, "activation")
        self.assertEqual(NodeCategory.MEMORY.value, "memory")
        self.assertEqual(NodeCategory.OTHER.value, "other")


class ClassifyNodeTest(absltest.TestCase):
    def test_classify_linear(self) -> None:
        model = nn.Linear(10, 5)
        traced = trace_model(model)

        for node in traced.graph.nodes:
            if node.op == "call_module":
                category = classify_node(node, traced)
                self.assertEqual(category, NodeCategory.LINEAR)

    def test_classify_relu(self) -> None:
        model = nn.ReLU()
        traced = trace_model(model)

        for node in traced.graph.nodes:
            if node.op == "call_module":
                category = classify_node(node, traced)
                self.assertEqual(category, NodeCategory.ACTIVATION)

    def test_classify_layernorm(self) -> None:
        model = nn.LayerNorm(10)
        traced = trace_model(model)

        for node in traced.graph.nodes:
            if node.op == "call_module":
                category = classify_node(node, traced)
                self.assertEqual(category, NodeCategory.NORM)

    def test_classify_embedding(self) -> None:
        model = nn.Embedding(100, 32)
        traced = trace_model(model)

        for node in traced.graph.nodes:
            if node.op == "call_module":
                category = classify_node(node, traced)
                self.assertEqual(category, NodeCategory.EMBEDDING)

    def test_classify_sequential(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.LayerNorm(5),
            nn.Linear(5, 2),
        )
        traced = trace_model(model)

        categories = []
        for node in traced.graph.nodes:
            if node.op == "call_module":
                categories.append(classify_node(node, traced))

        # Should have linear, activation, norm, linear
        self.assertIn(NodeCategory.LINEAR, categories)
        self.assertIn(NodeCategory.ACTIVATION, categories)
        self.assertIn(NodeCategory.NORM, categories)


class NodeInfoTest(absltest.TestCase):
    def test_node_info_creation(self) -> None:
        info = NodeInfo(
            name="test_node",
            category=NodeCategory.LINEAR,
            module_name="fc1",
            target="torch.nn.Linear",
            estimated_flops=1000,
            estimated_memory_bytes=4096,
        )

        self.assertEqual(info.name, "test_node")
        self.assertEqual(info.category, NodeCategory.LINEAR)
        self.assertEqual(info.module_name, "fc1")

    def test_node_info_to_dict(self) -> None:
        info = NodeInfo(
            name="test_node",
            category=NodeCategory.LINEAR,
            module_name="fc1",
            estimated_flops=1000,
            estimated_memory_bytes=4096,
            input_shapes=((32, 10),),
            output_shape=(32, 5),
        )

        d = info.to_dict()
        self.assertEqual(d["name"], "test_node")
        self.assertEqual(d["category"], "linear")
        self.assertEqual(d["module_name"], "fc1")
        self.assertEqual(d["estimated_flops"], 1000)

    def test_node_info_frozen(self) -> None:
        info = NodeInfo(
            name="test_node",
            category=NodeCategory.LINEAR,
        )

        with self.assertRaises(AttributeError):
            info.name = "new_name"  # type: ignore[misc]


if __name__ == "__main__":
    absltest.main()

