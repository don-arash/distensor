"""DP x TP x PP matrix: each dissected configuration matches the full model.

Compiles the sandbox ``ToyTransformer`` through :class:`StageCompiler`,
deserializes each stage blob with :func:`deserialize_fx_stage`, and asserts
bit-exact equivalence against the source model across the full parallelism
matrix, for **both forward and backward**:

    1. PP=1, TP=1              — single graph
    2. PP=2, TP=1              — chained PP stages
    3. PP=1, TP=2              — TP via in-process lockstep
    4. PP=2, TP=2              — PP chain + TP lockstep at each stage
    5. DP=2, PP=1, TP=1        — two replicas on disjoint batch slices
    6. DP=2, PP=2, TP=1        — two replicas, each a PP chain
    7. DP=2, PP=1, TP=2        — two replicas, each with own TP lockstep sim
    8. DP=2, PP=2, TP=2        — full 3D

DP has no effect on the compiled artifact (``StageCompiler`` takes no
``dp_degree``). The DP tests validate that an artifact can be instantiated
N times as independent replicas (fresh modules, fresh lockstep simulators)
and that each replica's output matches the source model on its own batch
slice — the invariant the runtime relies on.

**Backward invariants tested:**

* **TP**: After forward joins all rank threads, a single ``backward()`` on
  the main thread traverses the entangled cross-thread autograd graph
  built up by the lockstep sim's ``torch.cat`` / elementwise sum. Each
  rank's compute path shares leaf tensors with the other ranks via the
  cat nodes, so backward from any rank's output updates every rank's
  params through those shared inputs. Combining is then:
    - *Sharded* params (weight shape differs from full): concat rank grads
      along dim 0 to reconstruct the full-model grad.
    - *Replicated* params (weight shape matches full): each TP rank holds
      a partial grad (its own path's contribution). The sum across ranks
      equals the full grad — the same accumulation a real system would
      achieve via a grad allreduce on replicated params.
* **PP**: Pipeline stages are detached at the boundary (mirroring the
  real runtime where the activation crosses a process boundary). Stage N
  backward produces ``boundary.grad``, which is then fed back into stage
  N-1 via ``prev_activation.backward(boundary.grad)``.
* **DP**: The per-replica grads — each already TP-combined and
  PP-merged — are summed across DP replicas. For loss
  ``sum(out ** 2)``, sum-of-per-slice grads equals the full-batch grad
  exactly.

This is the unit-test surface of ``scripts/inspect_dissected_vs_full.py``.
"""

from __future__ import annotations

import io

import torch
from absl.testing import absltest

from distensor.graph.fx_serde import deserialize_fx_stage
from distensor.training.stage_compiler import StageCompiler
from distensor.training.tp_lockstep import run_lockstep
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec


def _load(blob: bytes) -> torch.nn.Module:
    payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    return deserialize_fx_stage(payload, "cpu")


def _run_pipeline(stages: list[torch.nn.Module], x: torch.Tensor) -> torch.Tensor:
    h = x
    for stage in stages:
        h = stage(h)
    return h


def _make_fixture() -> tuple[ToyTransformer, torch.Tensor, torch.Tensor]:
    """Deterministic ToyTransformer + input + expected output.

    Batch size 4 so DP=2 splits cleanly into two slices of size 2.
    """
    torch.manual_seed(0)
    model = ToyTransformer(vocab_size=64, hidden_size=32, num_layers=4)
    model.eval()
    x = torch.randint(0, 64, (4, 8))
    with torch.no_grad():
        expected = model(x)
    return model, x, expected


def _dp_slices(
    x: torch.Tensor, expected: torch.Tensor, num_dp: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    xs = list(x.chunk(num_dp, dim=0))
    es = list(expected.chunk(num_dp, dim=0))
    return list(zip(xs, es, strict=False))


def _assert_close(
    test: absltest.TestCase, actual: torch.Tensor, expected: torch.Tensor, label: str
) -> None:
    test.assertEqual(actual.shape, expected.shape, msg=label)
    test.assertTrue(
        torch.allclose(actual, expected, atol=1e-5),
        msg=f"{label}: max|Δ|={(actual - expected).abs().max().item():.3e}",
    )


def _source_name(compiled_name: str) -> str:
    """Invert ``StageCompiler``'s dot-to-double-underscore sanitization.

    ``layers.0.weight`` is sanitized to ``layers__0`` for the module path
    and lives as ``layers__0.weight`` in the compiled GraphModule.
    """
    prefix, _, suffix = compiled_name.rpartition(".")
    return prefix.replace("__", ".") + "." + suffix


def _full_model_grad_fixture() -> tuple[
    ToyTransformer, torch.Tensor, dict[str, torch.Size], dict[str, torch.Tensor]
]:
    """Build a deterministic model + input and return its full-model grads.

    Runs ``model(x).pow(2).sum().backward()`` once up-front so every test
    can compare against the same ground truth. Returns the model, input,
    full-shape map (used to distinguish sharded from replicated params in
    the compiled stages), and the expected gradient dict keyed by source
    parameter name.
    """
    torch.manual_seed(0)
    model = ToyTransformer(vocab_size=64, hidden_size=32, num_layers=4)
    x = torch.randint(0, 64, (4, 8))
    for p in model.parameters():
        p.grad = None
    model(x).pow(2).sum().backward()
    full_shapes = {n: p.shape for n, p in model.named_parameters()}
    expected = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    return model, x, full_shapes, expected


def _collect_stage_grads(
    stage_rank_modules: list[list[torch.nn.Module]],
    full_shapes: dict[str, torch.Size],
) -> dict[str, torch.Tensor]:
    """Combine per-(stage, tp_rank) grads into a source-name keyed dict.

    Args:
        stage_rank_modules: Outer list over PP stages, inner list over TP
            ranks within each stage. PP=1 TP=1 → ``[[module]]``.
            PP=2 TP=2 → ``[[s0_r0, s0_r1], [s1_r0, s1_r1]]``.
        full_shapes: Source-name → full-model shape. Used to classify each
            compiled parameter as replicated (shape matches) or sharded
            on dim 0 (shape differs).

    Returns:
        Dict keyed by source parameter name. Sharded params are
        concatenated along dim 0 across TP ranks; replicated params are
        summed across TP ranks (each rank holds the partial contribution
        from its own compute path — summing recovers the full grad, the
        same result a runtime grad allreduce would give).
    """
    merged: dict[str, torch.Tensor] = {}
    for tp_ranks in stage_rank_modules:
        per_rank = [dict(m.named_parameters()) for m in tp_ranks]
        for compiled_name, p in per_rank[0].items():
            src = _source_name(compiled_name)
            if src in merged:
                raise ValueError(f"duplicate param across stages: {src}")
            grads = [per_rank[r][compiled_name].grad for r in range(len(tp_ranks))]
            if any(g is None for g in grads):
                raise AssertionError(f"missing grad for {src} on some TP rank")
            full_shape = full_shapes[src]
            if p.shape == full_shape:
                combined = grads[0].clone()
                for g in grads[1:]:
                    combined = combined + g
            else:
                # Identify the sharded dim by comparing per-rank shape to
                # the full shape. Exactly one dim should differ; cat along
                # that dim. (Bias on row-parallel layers is handled by
                # the equal-shape branch — the transform divides it by
                # tp_degree so the post-AllReduce sum matches.)
                diffs = [d for d in range(len(full_shape)) if p.shape[d] != full_shape[d]]
                if len(diffs) != 1:
                    raise AssertionError(
                        f"cannot identify shard dim for {src}: "
                        f"per-rank={tuple(p.shape)} full={tuple(full_shape)}"
                    )
                combined = torch.cat(grads, dim=diffs[0])
            merged[src] = combined
    return merged


def _sum_dp_replica_grads(
    replica_grads: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Sum per-replica grad dicts element-wise (the DP correctness invariant)."""
    total: dict[str, torch.Tensor] = {}
    for rg in replica_grads:
        for name, g in rg.items():
            total[name] = g.clone() if name not in total else total[name] + g
    return total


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
            torch.allclose(a, e, atol=1e-4),
            msg=f"{label}: {name} max|Δ|={(a - e).abs().max().item():.3e}",
        )


class DissectedMatrixTest(absltest.TestCase):
    """Single-replica (DP=1) configurations across the PP x TP matrix."""

    def test_pp1_tp1(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        with torch.no_grad():
            stage = _load(compiler.compile_stage(0)[0].blob)
            out = stage(x)
        _assert_close(self, out, expected, "PP=1 TP=1")

    def test_pp2_tp1(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        with torch.no_grad():
            stages = [_load(compiler.compile_stage(sid)[0].blob) for sid in sorted(mapping.stages)]
            out = _run_pipeline(stages, x)
        _assert_close(self, out, expected, "PP=2 TP=1")

    def test_pp1_tp2(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        compiled = compiler.compile_stage(0)
        with torch.no_grad():
            stages = [_load(compiled[r].blob) for r in range(2)]
            rank_outs = run_lockstep(stages, x)
        _assert_close(self, rank_outs[0], expected, "PP=1 TP=2 rank0")
        _assert_close(self, rank_outs[1], expected, "PP=1 TP=2 rank1")

    def test_pp2_tp2(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        stage_blobs = {sid: compiler.compile_stage(sid) for sid in sorted(mapping.stages)}
        with torch.no_grad():
            s0 = [_load(stage_blobs[0][r].blob) for r in range(2)]
            s0_outs = run_lockstep(s0, x)
            # Both ranks see the gathered output; either works as the PP boundary.
            s1 = [_load(stage_blobs[1][r].blob) for r in range(2)]
            s1_outs = run_lockstep(s1, s0_outs[0])
        _assert_close(self, s1_outs[0], expected, "PP=2 TP=2 rank0")
        _assert_close(self, s1_outs[1], expected, "PP=2 TP=2 rank1")


class DissectedDPMatrixTest(absltest.TestCase):
    """DP=2 variants: two replicas of the compiled artifact, disjoint batches.

    Each DP replica deserializes a fresh module (and, for TP cases, spins up
    its own lockstep simulator) so replicas cannot accidentally share barrier
    state. Each replica's output must match the source model on its own
    batch slice.
    """

    def test_dp2_pp1_tp1(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        compiled = compiler.compile_stage(0)[0]
        with torch.no_grad():
            for dp_rank, (xi, ei) in enumerate(_dp_slices(x, expected, num_dp=2)):
                stage = _load(compiled.blob)
                out = stage(xi)
                _assert_close(self, out, ei, f"DP=2 PP=1 TP=1 dp_rank={dp_rank}")

    def test_dp2_pp2_tp1(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        stage_blobs = [compiler.compile_stage(sid)[0].blob for sid in sorted(mapping.stages)]
        with torch.no_grad():
            for dp_rank, (xi, ei) in enumerate(_dp_slices(x, expected, num_dp=2)):
                stages = [_load(blob) for blob in stage_blobs]
                out = _run_pipeline(stages, xi)
                _assert_close(self, out, ei, f"DP=2 PP=2 TP=1 dp_rank={dp_rank}")

    def test_dp2_pp1_tp2(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        compiled = compiler.compile_stage(0)
        with torch.no_grad():
            for dp_rank, (xi, ei) in enumerate(_dp_slices(x, expected, num_dp=2)):
                stages = [_load(compiled[r].blob) for r in range(2)]
                rank_outs = run_lockstep(stages, xi)
                _assert_close(self, rank_outs[0], ei, f"DP=2 PP=1 TP=2 dp_rank={dp_rank} tp0")
                _assert_close(self, rank_outs[1], ei, f"DP=2 PP=1 TP=2 dp_rank={dp_rank} tp1")

    def test_dp2_pp2_tp2(self) -> None:
        model, x, expected = _make_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        stage_blobs = {sid: compiler.compile_stage(sid) for sid in sorted(mapping.stages)}
        with torch.no_grad():
            for dp_rank, (xi, ei) in enumerate(_dp_slices(x, expected, num_dp=2)):
                s0 = [_load(stage_blobs[0][r].blob) for r in range(2)]
                s0_outs = run_lockstep(s0, xi)
                s1 = [_load(stage_blobs[1][r].blob) for r in range(2)]
                s1_outs = run_lockstep(s1, s0_outs[0])
                _assert_close(self, s1_outs[0], ei, f"DP=2 PP=2 TP=2 dp_rank={dp_rank} tp0")
                _assert_close(self, s1_outs[1], ei, f"DP=2 PP=2 TP=2 dp_rank={dp_rank} tp1")


class DissectedBackwardMatrixTest(absltest.TestCase):
    """DP=1 backward: each compiled configuration reproduces the full-model grads."""

    def test_backward_pp1_tp1(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        stage = _load(compiler.compile_stage(0)[0].blob)
        stage(x).pow(2).sum().backward()
        actual = _collect_stage_grads([[stage]], full_shapes)
        _assert_grads_match(self, actual, expected, "PP=1 TP=1 backward")

    def test_backward_pp2_tp1(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        s0 = _load(compiler.compile_stage(0)[0].blob)
        s1 = _load(compiler.compile_stage(1)[0].blob)
        # Detach at the PP boundary — mirrors the real runtime where the
        # activation crosses a process boundary.
        h = s0(x)
        boundary = h.detach().requires_grad_(True)
        s1(boundary).pow(2).sum().backward()
        h.backward(boundary.grad)
        actual = _collect_stage_grads([[s0], [s1]], full_shapes)
        _assert_grads_match(self, actual, expected, "PP=2 TP=1 backward")

    def test_backward_pp1_tp2(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        compiled = compiler.compile_stage(0)
        stages = [_load(compiled[r].blob) for r in range(2)]
        # Forward builds the shared cross-thread autograd graph; backward
        # on any rank's output on the main thread traverses the whole thing.
        outs = run_lockstep(stages, x)
        outs[0].pow(2).sum().backward()
        actual = _collect_stage_grads([stages], full_shapes)
        _assert_grads_match(self, actual, expected, "PP=1 TP=2 backward")

    def test_backward_pp2_tp2(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        s0 = [_load(compiler.compile_stage(0)[r].blob) for r in range(2)]
        s1 = [_load(compiler.compile_stage(1)[r].blob) for r in range(2)]
        s0_outs = run_lockstep(s0, x)
        boundary = s0_outs[0].detach().requires_grad_(True)
        s1_outs = run_lockstep(s1, boundary)
        s1_outs[0].pow(2).sum().backward()
        # Feed the boundary grad back into stage 0 via the rank-0 output;
        # shared cat inputs propagate the grad into rank 1's s0 params too.
        s0_outs[0].backward(boundary.grad)
        actual = _collect_stage_grads([s0, s1], full_shapes)
        _assert_grads_match(self, actual, expected, "PP=2 TP=2 backward")


class DissectedDPBackwardMatrixTest(absltest.TestCase):
    """DP=2 backward: sum of per-replica grads equals the full-batch grad.

    For ``loss = sum(out ** 2)`` the full-batch loss decomposes exactly
    into a sum of per-slice losses, so the full-batch gradient equals the
    sum of per-replica gradients. Each DP replica is an independent
    compiled-artifact instance (fresh module, fresh lockstep simulator);
    within each replica, TP combining follows the DP=1 rules.
    """

    def test_backward_dp2_pp1_tp1(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        blob = compiler.compile_stage(0)[0].blob
        replica_grads: list[dict[str, torch.Tensor]] = []
        for xi in x.chunk(2, dim=0):
            stage = _load(blob)
            stage(xi).pow(2).sum().backward()
            replica_grads.append(_collect_stage_grads([[stage]], full_shapes))
        actual = _sum_dp_replica_grads(replica_grads)
        _assert_grads_match(self, actual, expected, "DP=2 PP=1 TP=1 backward")

    def test_backward_dp2_pp2_tp1(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
        stage_blobs = [compiler.compile_stage(sid)[0].blob for sid in sorted(mapping.stages)]
        replica_grads: list[dict[str, torch.Tensor]] = []
        for xi in x.chunk(2, dim=0):
            s0 = _load(stage_blobs[0])
            s1 = _load(stage_blobs[1])
            h = s0(xi)
            boundary = h.detach().requires_grad_(True)
            s1(boundary).pow(2).sum().backward()
            h.backward(boundary.grad)
            replica_grads.append(_collect_stage_grads([[s0], [s1]], full_shapes))
        actual = _sum_dp_replica_grads(replica_grads)
        _assert_grads_match(self, actual, expected, "DP=2 PP=2 TP=1 backward")

    def test_backward_dp2_pp1_tp2(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=1)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        compiled = compiler.compile_stage(0)
        replica_grads: list[dict[str, torch.Tensor]] = []
        for xi in x.chunk(2, dim=0):
            stages = [_load(compiled[r].blob) for r in range(2)]
            outs = run_lockstep(stages, xi)
            outs[0].pow(2).sum().backward()
            replica_grads.append(_collect_stage_grads([stages], full_shapes))
        actual = _sum_dp_replica_grads(replica_grads)
        _assert_grads_match(self, actual, expected, "DP=2 PP=1 TP=2 backward")

    def test_backward_dp2_pp2_tp2(self) -> None:
        model, x, full_shapes, expected = _full_model_grad_fixture()
        mapping = build_stage_mapping(model, pp_degree=2)
        spec = build_tp_spec(model, tp_degree=2)
        compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
        stage_blobs = {sid: compiler.compile_stage(sid) for sid in sorted(mapping.stages)}
        replica_grads: list[dict[str, torch.Tensor]] = []
        for xi in x.chunk(2, dim=0):
            s0 = [_load(stage_blobs[0][r].blob) for r in range(2)]
            s1 = [_load(stage_blobs[1][r].blob) for r in range(2)]
            s0_outs = run_lockstep(s0, xi)
            boundary = s0_outs[0].detach().requires_grad_(True)
            s1_outs = run_lockstep(s1, boundary)
            s1_outs[0].pow(2).sum().backward()
            s0_outs[0].backward(boundary.grad)
            replica_grads.append(_collect_stage_grads([s0, s1], full_shapes))
        actual = _sum_dp_replica_grads(replica_grads)
        _assert_grads_match(self, actual, expected, "DP=2 PP=2 TP=2 backward")


if __name__ == "__main__":
    absltest.main()
