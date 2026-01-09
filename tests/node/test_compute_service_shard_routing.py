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

    def _serialize(self, obj: object) -> bytes:
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.getvalue()

    def test_refuses_loading_different_stage_for_same_job(self) -> None:
        buffer = TensorBuffer()
        shards: dict[str, ModelShard] = {}
        svc = ComputeServiceImpl(node_id="n1", buffer=buffer, shards=shards, device="cpu")

        mod0 = nn.Sequential(nn.Linear(4, 4))
        req0 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=0,
            layer_names=["layers.0"],
            model_state=self._serialize(mod0),
            is_first_stage=True,
            is_last_stage=False,
            dp_rank=0,
            dp_degree=1,
            tp_rank=0,
            tp_degree=1,
        )
        resp0 = svc.LoadModelShard(req0, context=None)  # type: ignore[arg-type]
        self.assertTrue(resp0.success, resp0.error_message)

        mod1 = nn.Sequential(nn.Linear(4, 4))
        req1 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=1,
            layer_names=["layers.1"],
            model_state=self._serialize(mod1),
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
        mod0 = nn.Sequential(nn.Linear(4, 4))
        req0 = LoadShardRequest(
            job_id=JobId(uuid="job1"),
            stage_id=0,
            layer_names=["layers.0"],
            model_state=self._serialize(mod0),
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
        activations = self._serialize(x)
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

