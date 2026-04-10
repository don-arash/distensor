"""Tests for ``distensor.graph.tp_ops``."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.graph.tp_ops import (
    tp_allgather,
    tp_allreduce,
    wire_tp_executor,
)
from distensor.graph.tracer import trace_model


class MarkerNoOpTest(absltest.TestCase):
    def test_tp_allreduce_is_noop(self) -> None:
        x = torch.randn(4, 8)
        self.assertTrue(torch.equal(tp_allreduce(x), x))

    def test_tp_allgather_is_noop(self) -> None:
        x = torch.randn(4, 8)
        self.assertTrue(torch.equal(tp_allgather(x), x))


class _Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class WireTPExecutorTest(absltest.TestCase):
    def _build_gm_with_markers(self) -> torch.fx.GraphModule:
        gm = trace_model(_Wrapper())

        linear_node = next(n for n in gm.graph.nodes if n.op == "call_module")
        with gm.graph.inserting_after(linear_node):
            ar = gm.graph.call_function(tp_allreduce, args=(linear_node,))
        linear_node.replace_all_uses_with(ar)
        ar.args = (linear_node,)

        gm.graph.lint()
        gm.recompile()
        return gm

    def test_wires_allreduce_with_unique_sync_id(self) -> None:
        gm = self._build_gm_with_markers()
        executor = MagicMock()
        executor.allreduce.return_value = torch.zeros(2, 8)

        wire_tp_executor(gm, executor, micro_batch_id=3)

        x = torch.randn(2, 8)
        gm(x)

        executor.allreduce.assert_called_once()
        kwargs = executor.allreduce.call_args.kwargs
        self.assertEqual(kwargs["sync_id"], "tp_mb3_ar0")

    def test_multiple_markers_get_unique_sync_ids(self) -> None:
        gm = trace_model(_Wrapper())

        linear_node = next(n for n in gm.graph.nodes if n.op == "call_module")
        with gm.graph.inserting_after(linear_node):
            ar1 = gm.graph.call_function(tp_allreduce, args=(linear_node,))
        linear_node.replace_all_uses_with(ar1)
        ar1.args = (linear_node,)
        with gm.graph.inserting_after(ar1):
            ag1 = gm.graph.call_function(tp_allgather, args=(ar1,))
        ar1.replace_all_uses_with(ag1)
        ag1.args = (ar1,)

        gm.graph.lint()
        gm.recompile()

        executor = MagicMock()
        executor.allreduce.return_value = torch.zeros(2, 8)
        executor.allgather.return_value = torch.zeros(2, 8)

        wire_tp_executor(gm, executor, micro_batch_id=5)
        gm(torch.randn(2, 8))

        self.assertEqual(executor.allreduce.call_args.kwargs["sync_id"], "tp_mb5_ar0")
        self.assertEqual(executor.allgather.call_args.kwargs["sync_id"], "tp_mb5_ag1")
        self.assertEqual(executor.allgather.call_args.kwargs["gather_dim"], -1)


if __name__ == "__main__":
    absltest.main()
