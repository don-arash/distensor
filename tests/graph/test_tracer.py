"""Tests for graph.tracer module."""

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.exceptions import TraceabilityError
from distensor.graph.tracer import (
    get_graph_signature,
    is_traceable,
    trace_model,
)


class TraceModelTest(absltest.TestCase):
    def test_simple_linear(self) -> None:
        model = nn.Linear(10, 5)
        traced = trace_model(model)

        self.assertIsNotNone(traced)
        self.assertIsNotNone(traced.graph)

    def test_sequential_model(self) -> None:
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2),
        )
        traced = trace_model(model)

        self.assertIsNotNone(traced)
        # Should have nodes for each operation
        nodes = list(traced.graph.nodes)
        self.assertGreater(len(nodes), 0)

    def test_nested_module(self) -> None:
        class NestedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(10, 5)
                self.fc2 = nn.Linear(5, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = torch.relu(self.fc1(x))
                return self.fc2(x)

        model = NestedModel()
        traced = trace_model(model)

        self.assertIsNotNone(traced)

    def test_non_traceable_model_raises_error(self) -> None:
        class DynamicModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(10, 5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Data-dependent control flow - not traceable
                if x.sum() > 0:
                    return self.fc(x)
                else:
                    return -self.fc(x)

        model = DynamicModel()
        with self.assertRaises(TraceabilityError) as ctx:
            trace_model(model)

        # Error should have useful details
        error = ctx.exception
        self.assertIn("model_class", error.details)
        self.assertEqual(error.details["model_class"], "DynamicModel")

    def test_traceable_with_concrete_args(self) -> None:
        class ConditionalModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(10, 5)
                self.fc2 = nn.Linear(10, 5)

            def forward(self, x: torch.Tensor, use_fc1: bool = True) -> torch.Tensor:
                if use_fc1:
                    return self.fc1(x)
                return self.fc2(x)

        model = ConditionalModel()
        # Trace with concrete_args to resolve branch
        traced = trace_model(model, concrete_args={"use_fc1": True})

        self.assertIsNotNone(traced)


class IsTraceableTest(absltest.TestCase):
    def test_traceable_model(self) -> None:
        model = nn.Linear(10, 5)
        self.assertTrue(is_traceable(model))

    def test_non_traceable_model(self) -> None:
        class DynamicModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if x.sum() > 0:
                    return x * 2
                return x * 3

        model = DynamicModel()
        self.assertFalse(is_traceable(model))


class GetGraphSignatureTest(absltest.TestCase):
    def test_single_input_single_output(self) -> None:
        model = nn.Linear(10, 5)
        traced = trace_model(model)
        sig = get_graph_signature(traced)

        self.assertIn("inputs", sig)
        self.assertIn("outputs", sig)
        self.assertIn("num_nodes", sig)
        self.assertEqual(len(sig["inputs"]), 1)

    def test_multiple_inputs(self) -> None:
        class MultiInputModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(10, 5)

            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return self.fc(x + y)

        model = MultiInputModel()
        traced = trace_model(model)
        sig = get_graph_signature(traced)

        self.assertEqual(len(sig["inputs"]), 2)


if __name__ == "__main__":
    absltest.main()

