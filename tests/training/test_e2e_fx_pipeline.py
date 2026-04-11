"""End-to-end FX pipeline integration test for the shard-distribution rework.

Drives a LLaMA-like model through the full producer→worker path:

    StageCompiler.compile_stage()
        → torch.save(fx_payload)
        → ModelShard.load_from_bytes()
        → ModelShard.forward()

Validates that the deserialized stages reproduce the source model's outputs
end-to-end, both in the single-rank case and across a two-stage pipeline.
TP wiring is unit-tested elsewhere — this file proves the FX-graph payload
round-trip is faithful for non-trivial blocks (RMSNorm, residuals, SiLU MLP).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from absl.testing import absltest

from distensor.nn.sharding.stage_mapping import StageMapping
from distensor.node.config import ShardMetadata
from distensor.node.shard import ModelShard
from distensor.training.stage_compiler import StageCompiler


class _LlamaBlock(nn.Module):
    """Minimal LLaMA-style block: pre-norm, simplified attention, SiLU MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp_up = nn.Linear(dim, dim * 4, bias=False)
        self.mlp_down = nn.Linear(dim * 4, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.o_proj(self.q_proj(self.norm1(x)))
        h = h + self.mlp_down(F.silu(self.mlp_up(self.norm2(h))))
        return h


class _LlamaLike(nn.Module):
    def __init__(self, dim: int = 16, num_blocks: int = 2) -> None:
        super().__init__()
        self.block_0 = _LlamaBlock(dim)
        self.block_1 = _LlamaBlock(dim)
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, dim, bias=False)
        assert num_blocks == 2  # test fixture is hard-wired

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block_0(x)
        x = self.block_1(x)
        return self.head(self.norm(x))


def _compile_and_load(
    model: nn.Module,
    stage_mapping: StageMapping,
    stage_id: int,
    *,
    is_first_stage: bool,
    is_last_stage: bool,
) -> ModelShard:
    compiler = StageCompiler(
        model=model, stage_mapping=stage_mapping, tp_spec=None, tp_degree=1
    )
    compiled = compiler.compile_stage(stage_id)[0]
    shard = ModelShard(
        metadata=ShardMetadata(
            job_id="e2e",
            stage_id=stage_id,
            is_first_stage=is_first_stage,
            is_last_stage=is_last_stage,
        ),
        device="cpu",
    )
    shard.load_from_bytes(compiled.blob)
    return shard


class SingleStageE2ETest(absltest.TestCase):
    """One pipeline stage holding the entire LLaMA-like model."""

    def test_compile_serialize_load_forward_matches_source(self) -> None:
        torch.manual_seed(0)
        model = _LlamaLike(dim=16)
        x = torch.randn(2, 4, 16)
        expected = model(x)

        mapping = StageMapping.from_dict({0: ["block_0", "block_1", "norm", "head"]})
        shard = _compile_and_load(
            model, mapping, stage_id=0, is_first_stage=True, is_last_stage=True
        )

        result = shard.forward(x.clone(), micro_batch_id=0)
        self.assertEqual(result.output.shape, expected.shape)
        self.assertTrue(
            torch.allclose(result.output, expected, atol=1e-5),
            msg=f"max diff = {(result.output - expected).abs().max().item()}",
        )


class TwoStagePipelineE2ETest(absltest.TestCase):
    """Two pipeline stages: block_0 on stage 0, block_1+norm+head on stage 1."""

    def test_two_stages_chain_to_full_output(self) -> None:
        torch.manual_seed(0)
        model = _LlamaLike(dim=16)
        x = torch.randn(2, 4, 16)
        expected = model(x)

        mapping = StageMapping.from_dict({0: ["block_0"], 1: ["block_1", "norm", "head"]})
        stage0 = _compile_and_load(
            model, mapping, stage_id=0, is_first_stage=True, is_last_stage=False
        )
        stage1 = _compile_and_load(
            model, mapping, stage_id=1, is_first_stage=False, is_last_stage=True
        )

        h = stage0.forward(x.clone(), micro_batch_id=0).output
        # detach + clone to mimic the activation crossing the PP boundary
        out = stage1.forward(h.detach().clone(), micro_batch_id=0).output

        self.assertEqual(out.shape, expected.shape)
        self.assertTrue(
            torch.allclose(out, expected, atol=1e-5),
            msg=f"max diff = {(out - expected).abs().max().item()}",
        )


class _FlatTransformer(nn.Module):
    """Transformer-style model where the activation function lives in the
    *parent* forward, not inside child modules.

    This is the realistic shape that ``sandbox.models.ToyTransformer`` has,
    and it's the case that exposes the bug where ``StageCompiler`` drops
    parent-level ``call_function`` nodes (like ``F.relu``) when wrapping
    children in a synthetic stage module instead of partitioning the full
    traced graph.
    """

    def __init__(self, dim: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(num_layers))
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.head(x)


class ParentLevelOpsE2ETest(absltest.TestCase):
    """Models with parent-level ``F.relu`` between child calls.

    These tests fail with the synthetic ``_StageModule`` chaining shortcut
    because parent-level ops disappear; they only pass once StageCompiler
    partitions the full traced graph.
    """

    def test_single_stage_preserves_parent_level_relu(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        x = torch.randn(2, 4, 16)
        expected = model(x)

        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "head"]}
        )
        shard = _compile_and_load(
            model, mapping, stage_id=0, is_first_stage=True, is_last_stage=True
        )

        out = shard.forward(x.clone(), micro_batch_id=0).output
        self.assertTrue(
            torch.allclose(out, expected, atol=1e-5),
            msg=f"max|Δ| = {(out - expected).abs().max().item():.3e}",
        )

    def test_two_stages_preserve_parent_level_relu(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        x = torch.randn(2, 4, 16)
        expected = model(x)

        mapping = StageMapping.from_dict(
            {
                0: ["embed", "layers.0", "layers.1"],
                1: ["layers.2", "layers.3", "head"],
            }
        )
        stage0 = _compile_and_load(
            model, mapping, stage_id=0, is_first_stage=True, is_last_stage=False
        )
        stage1 = _compile_and_load(
            model, mapping, stage_id=1, is_first_stage=False, is_last_stage=True
        )

        h = stage0.forward(x.clone(), micro_batch_id=0).output
        out = stage1.forward(h.detach().clone(), micro_batch_id=0).output

        self.assertTrue(
            torch.allclose(out, expected, atol=1e-5),
            msg=f"max|Δ| = {(out - expected).abs().max().item():.3e}",
        )


if __name__ == "__main__":
    absltest.main()
