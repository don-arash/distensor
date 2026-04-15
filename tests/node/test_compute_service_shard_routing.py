"""Tests for shard routing and stage correctness on a worker."""

from __future__ import annotations

import io
import unittest
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.node.server import TensorBuffer
from distensor.node.services.compute import ComputeServiceImpl
from distensor.proto import (
    ForwardMicrobatch,
    JobId,
    LoadShardRequest,
    PipelineCommand,
)

if TYPE_CHECKING:
    from distensor.node.shard import ModelShard


class TestComputeServiceShardRouting(unittest.TestCase):
    """Ensure workers reject mismatched stage shards/commands."""

    def _serialize_module(self, module: nn.Module) -> bytes:
        """Serialize a module via the real FX-graph path used in production.

        Wraps ``module`` in a thin ``_StageModule`` whose ``forward()`` chains
        children sequentially (matching the contract enforced by
        ``StageCompiler`` in Step 1 of the rework), traces it with
        ``trace_model``, and serializes via ``serialize_stage_as_fx``. This
        deliberately exercises the new path so that this test doubles as
        integration coverage of the FX serializer.
        """
        from distensor.graph.fx_serde import serialize_stage_as_fx
        from distensor.graph.tracer import trace_model

        class _StageModule(nn.Module):
            def __init__(self, child: nn.Module) -> None:
                super().__init__()
                self.child = child

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.child(x)

        gm = trace_model(_StageModule(module))
        payload = serialize_stage_as_fx(gm)
        buf = io.BytesIO()
        torch.save(payload, buf)
        return buf.getvalue()

    def _serialize_tensor(self, tensor: torch.Tensor) -> bytes:
        """Serialize a raw tensor."""
        buf = io.BytesIO()
        torch.save(tensor, buf)
        return buf.getvalue()

    def test_refuses_loading_different_stage_for_same_job(self) -> None:
        buffer = TensorBuffer()
        shards: dict[str, ModelShard] = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        mod0 = nn.Linear(4, 4)
        req0 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=0,
            layer_names=["layers.0"],
            model_state=self._serialize_module(mod0),
            is_first_stage=True,
            is_last_stage=False,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=1,
        )
        resp0 = svc.LoadModelShard(req0, context=None)  # type: ignore[arg-type]
        self.assertTrue(resp0.success, resp0.error_message)

        mod1 = nn.Linear(4, 4)
        req1 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=1,
            layer_names=["layers.1"],
            model_state=self._serialize_module(mod1),
            is_first_stage=False,
            is_last_stage=True,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=1,
        )
        resp1 = svc.LoadModelShard(req1, context=None)  # type: ignore[arg-type]
        self.assertFalse(resp1.success)
        self.assertIn("Refusing to load", resp1.error_message)

    def test_forward_rejects_target_stage_mismatch(self) -> None:
        buffer = TensorBuffer()
        shards: dict[str, ModelShard] = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        # Load stage 0 shard.
        mod0 = nn.Linear(4, 4)
        req0 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=0,
            layer_names=["layers.0"],
            model_state=self._serialize_module(mod0),
            is_first_stage=True,
            is_last_stage=False,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=1,
        )
        resp0 = svc.LoadModelShard(req0, context=None)  # type: ignore[arg-type]
        self.assertTrue(resp0.success, resp0.error_message)

        # Send a forward for target_stage=1 to this worker; it must reject.
        x = torch.randn(2, 4)
        activations = self._serialize_tensor(x)
        fwd = ForwardMicrobatch(
            micro_batch_id=0,
            activations=activations,
            source_stage=-1,
            target_stage=1,
            job_id=JobId(uuid="job1"),
        )
        cmd = PipelineCommand(forward=fwd)

        results = list(svc.ExecuteCommand(iter([cmd]), context=None))  # type: ignore[arg-type]
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].success)


if __name__ == "__main__":
    unittest.main()
