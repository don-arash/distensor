"""End-to-end FX pipeline integration test for the shard-distribution rework.

Drives a LLaMA-like model through the full producer→worker path:

    StageCompiler.compile_stage()
        → torch.save(fx_payload)
        → ModelShard.load_from_bytes()
        → ModelShard.forward() / .backward()

Validates that the deserialized stages reproduce the source model's outputs
**and gradients** end-to-end, both in the single-rank case and across a
two-stage pipeline. TP wiring is unit-tested elsewhere — this file proves
the FX-graph payload round-trip is faithful for non-trivial blocks (RMSNorm,
residuals, SiLU MLP) including the backward pass.

Backward is exercised via :meth:`ModelShard.backward`, which unwinds the
saved forward activations inside the shard (``ForwardResult.output`` is
detached before it leaves ``forward()``, so the autograd graph is only
reachable through the shard). For ``loss = sum(out ** 2)`` the upstream
gradient is ``grad_output = 2 * out``; we pass this to the last stage
and chain ``BackwardResult.grad_input`` into the previous stage.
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
    device: str = "cpu",
) -> ModelShard:
    compiler = StageCompiler(model=model, stage_mapping=stage_mapping, tp_spec=None, tp_degree=1)
    compiled = compiler.compile_stage(stage_id)[0]
    shard = ModelShard(
        metadata=ShardMetadata(
            job_id="e2e",
            stage_id=stage_id,
            is_first_stage=is_first_stage,
            is_last_stage=is_last_stage,
        ),
        device=device,
    )
    shard.load_from_bytes(compiled.blob)
    return shard


def _mps_available() -> bool:
    return torch.backends.mps.is_available() and torch.backends.mps.is_built()


def _source_name(compiled_name: str) -> str:
    """Invert ``StageCompiler``'s dot→``__`` module-path sanitization.

    ``block_0.q_proj.weight`` is flattened to a root submodule named
    ``block_0__q_proj`` in the compiled GraphModule, with parameter
    ``block_0__q_proj.weight``. Reversing that gives the source name.
    """
    prefix, _, suffix = compiled_name.rpartition(".")
    return prefix.replace("__", ".") + "." + suffix


def _full_backward_grads(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Full-model ground truth grads for ``loss = sum(out ** 2)``."""
    for p in model.parameters():
        p.grad = None
    model(x).pow(2).sum().backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def _shard_grads(shard: ModelShard) -> dict[str, torch.Tensor]:
    """Return shard param grads keyed by source (un-sanitized) name.

    Grads are moved to CPU so that comparisons against the full-model
    reference (always computed on CPU) don't silently fail on a device
    mismatch when the shard is on MPS/CUDA.
    """
    return {
        _source_name(n): p.grad.detach().cpu().clone()
        for n, p in shard.module.named_parameters()
        if p.grad is not None
    }


def _assert_grads_match(
    test: absltest.TestCase,
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    label: str,
) -> None:
    test.assertEqual(set(actual), set(expected), msg=f"{label}: param set mismatch")
    for name in sorted(expected):
        a, e = actual[name], expected[name]
        test.assertEqual(a.shape, e.shape, msg=f"{label}: {name} shape")
        test.assertTrue(
            torch.allclose(a, e, atol=1e-5),
            msg=f"{label}: {name} max|Δ|={(a - e).abs().max().item():.3e}",
        )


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

    def _run_single_stage_backward(self, device: str) -> None:
        torch.manual_seed(0)
        model = _LlamaLike(dim=16)
        x = torch.randn(2, 4, 16)
        expected = _full_backward_grads(model, x)

        mapping = StageMapping.from_dict({0: ["block_0", "block_1", "norm", "head"]})
        shard = _compile_and_load(
            model,
            mapping,
            stage_id=0,
            is_first_stage=True,
            is_last_stage=True,
            device=device,
        )

        result = shard.forward(x.clone(), micro_batch_id=0)
        # loss = sum(out**2) → d(loss)/d(out) = 2*out
        shard.backward(grad_output=2 * result.output, micro_batch_id=0)

        _assert_grads_match(
            self, _shard_grads(shard), expected, f"LlamaLike single stage on {device}"
        )

    def test_compile_serialize_load_backward_matches_source(self) -> None:
        self._run_single_stage_backward("cpu")

    @absltest.skipUnless(_mps_available(), "MPS not available on this machine")
    def test_compile_serialize_load_backward_matches_source_mps(self) -> None:
        self._run_single_stage_backward("mps")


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

    def _run_two_stages_backward(self, device: str) -> None:
        torch.manual_seed(0)
        model = _LlamaLike(dim=16)
        x = torch.randn(2, 4, 16)
        expected = _full_backward_grads(model, x)

        mapping = StageMapping.from_dict({0: ["block_0"], 1: ["block_1", "norm", "head"]})
        stage0 = _compile_and_load(
            model,
            mapping,
            stage_id=0,
            is_first_stage=True,
            is_last_stage=False,
            device=device,
        )
        stage1 = _compile_and_load(
            model,
            mapping,
            stage_id=1,
            is_first_stage=False,
            is_last_stage=True,
            device=device,
        )

        h = stage0.forward(x.clone(), micro_batch_id=0).output
        out = stage1.forward(h.detach().clone(), micro_batch_id=0).output
        # Last stage: seed backward with d(loss)/d(out) = 2*out.
        bwd1 = stage1.backward(grad_output=2 * out, micro_batch_id=0)
        # Previous stage: feed grad_input from the next stage back upstream.
        stage0.backward(grad_output=bwd1.grad_input, micro_batch_id=0)

        merged = {**_shard_grads(stage0), **_shard_grads(stage1)}
        _assert_grads_match(self, merged, expected, f"LlamaLike two stages on {device}")

    def test_two_stages_backward_matches_source(self) -> None:
        self._run_two_stages_backward("cpu")

    @absltest.skipUnless(_mps_available(), "MPS not available on this machine")
    def test_two_stages_backward_matches_source_mps(self) -> None:
        self._run_two_stages_backward("mps")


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

    def test_single_stage_backward_preserves_parent_level_relu(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        x = torch.randn(2, 4, 16)
        expected = _full_backward_grads(model, x)

        mapping = StageMapping.from_dict(
            {0: ["embed", "layers.0", "layers.1", "layers.2", "layers.3", "head"]}
        )
        shard = _compile_and_load(
            model, mapping, stage_id=0, is_first_stage=True, is_last_stage=True
        )

        result = shard.forward(x.clone(), micro_batch_id=0)
        shard.backward(grad_output=2 * result.output, micro_batch_id=0)

        _assert_grads_match(self, _shard_grads(shard), expected, "FlatTransformer single stage")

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

    def test_two_stages_backward_preserve_parent_level_relu(self) -> None:
        torch.manual_seed(0)
        model = _FlatTransformer(dim=16, num_layers=4)
        x = torch.randn(2, 4, 16)
        expected = _full_backward_grads(model, x)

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
        bwd1 = stage1.backward(grad_output=2 * out, micro_batch_id=0)
        stage0.backward(grad_output=bwd1.grad_input, micro_batch_id=0)

        merged = {**_shard_grads(stage0), **_shard_grads(stage1)}
        _assert_grads_match(self, merged, expected, "FlatTransformer two stages")


if __name__ == "__main__":
    absltest.main()
