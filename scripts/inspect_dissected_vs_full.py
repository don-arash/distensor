"""Validate that the dissected (FX-compiled) sandbox model matches the full model.

For each parallel configuration we compile the sandbox ``ToyTransformer``
through ``StageCompiler``, deserialize each stage's blob with
``deserialize_fx_stage``, and compare against the source model's output:

  1. PP=1, TP=1             — single graph; should be bit-equivalent
  2. PP=2, TP=1             — chained PP stages; should be bit-equivalent
  3. PP=1, TP=2             — TP via a real lockstep simulator wired with
                              ``wire_tp_executor``; should be bit-equivalent
  4. PP=2, TP=2             — PP chain + TP lockstep at each stage
  5. DP=2, PP=1, TP=1       — two replicas on disjoint batch slices
  6. DP=2, PP=2, TP=1       — two replicas, each a PP chain
  7. DP=2, PP=1, TP=2       — two replicas, each with its own TP lockstep
  8. DP=2, PP=2, TP=2       — full 3D: DP replicas × PP chain × TP lockstep

DP has no effect on the compiled artifact (``StageCompiler`` takes no
``dp_degree``) — every DP replica loads an identical blob. The DP cases
therefore validate that an artifact can be instantiated N times as
independent replicas (fresh modules, fresh lockstep simulators) and that
each replica's output matches the source model's output on its own batch
slice. This mirrors the property the runtime relies on: DP is purely a
batch-sharding + grad-sync concern, never a compile-time concern.

The TP cases use a tiny in-process lockstep ``TPSyncExecutor`` stand-in:
each rank runs its forward in a thread and the executor blocks until both
ranks have submitted their tensor for a given ``sync_id``, then returns
the AllGathered concat (or AllReduced sum) to each.

Run via:

    uv run python scripts/inspect_dissected_vs_full.py
"""

from __future__ import annotations

import io

import torch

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


def _format_diff(a: torch.Tensor, b: torch.Tensor) -> str:
    return f"max|Δ|={(a - b).abs().max().item():.3e}  mean|Δ|={(a - b).abs().mean().item():.3e}"


def case_pp1_tp1(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[PP=1 TP=1]  single stage, no sharding")
    mapping = build_stage_mapping(model, pp_degree=1)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
    compiled = compiler.compile_stage(0)[0]
    stage = _load(compiled.blob)
    out = stage(x)
    ok = torch.allclose(out, expected, atol=1e-5)
    print(f"  modules in stage: {list(mapping.stages[0])}")
    print(f"  param_count={compiled.param_count}  blob={len(compiled.blob)}B")
    print(f"  match={ok}  {_format_diff(out, expected)}")
    assert ok, "PP=1 TP=1 dissected graph diverged from full model"


def case_pp2_tp1(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[PP=2 TP=1]  two pipeline stages, no sharding")
    mapping = build_stage_mapping(model, pp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
    stages = []
    for stage_id in sorted(mapping.stages):
        compiled = compiler.compile_stage(stage_id)[0]
        stages.append(_load(compiled.blob))
        print(f"  stage {stage_id} modules: {list(mapping.stages[stage_id])}")
    out = _run_pipeline(stages, x)
    ok = torch.allclose(out, expected, atol=1e-5)
    print(f"  match={ok}  {_format_diff(out, expected)}")
    assert ok, "PP=2 TP=1 chained stages diverged from full model"


def case_pp1_tp2(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[PP=1 TP=2]  single stage, column-parallel TP (lockstep)")
    mapping = build_stage_mapping(model, pp_degree=1)
    spec = build_tp_spec(model, tp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
    compiled = compiler.compile_stage(0)
    stages = [_load(compiled[r].blob) for r in range(2)]

    rank_outs = run_lockstep(stages, x)
    print(f"  rank0 out shape: {tuple(rank_outs[0].shape)}")
    print(f"  rank1 out shape: {tuple(rank_outs[1].shape)}")

    # With wire_tp_executor binding markers to the lockstep simulator, each
    # rank's final ``head`` output is sharded along the vocab dim. The trailing
    # AllGather marker on head returns the gathered concat to BOTH ranks, so
    # both rank outputs should equal the full model's output.
    ok0 = torch.allclose(rank_outs[0], expected, atol=1e-5)
    ok1 = torch.allclose(rank_outs[1], expected, atol=1e-5)
    print(f"  rank0 match={ok0}  {_format_diff(rank_outs[0], expected)}")
    print(f"  rank1 match={ok1}  {_format_diff(rank_outs[1], expected)}")
    assert ok0 and ok1, "PP=1 TP=2 dissected graph diverged from full model"


def case_pp2_tp2(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[PP=2 TP=2]  two PP stages, two TP ranks (lockstep at each stage)")
    mapping = build_stage_mapping(model, pp_degree=2)
    spec = build_tp_spec(model, tp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
    stage_blobs = {sid: compiler.compile_stage(sid) for sid in sorted(mapping.stages)}
    print(f"  compiled stages: {sorted(stage_blobs)}, ranks per stage: {sorted(stage_blobs[0])}")

    s0_modules = [_load(stage_blobs[0][r].blob) for r in range(2)]
    s0_outs = run_lockstep(s0_modules, x)
    print(f"  stage0 rank0 hidden: {tuple(s0_outs[0].shape)}")

    # Both ranks of stage 0 see the gathered output (lockstep AllGather), so
    # we can feed either as the boundary tensor for stage 1.
    boundary = s0_outs[0]
    s1_modules = [_load(stage_blobs[1][r].blob) for r in range(2)]
    s1_outs = run_lockstep(s1_modules, boundary)

    print(f"  stage1 rank0 out: {tuple(s1_outs[0].shape)}  expected: {tuple(expected.shape)}")
    ok0 = torch.allclose(s1_outs[0], expected, atol=1e-5)
    ok1 = torch.allclose(s1_outs[1], expected, atol=1e-5)
    print(f"  rank0 match={ok0}  {_format_diff(s1_outs[0], expected)}")
    print(f"  rank1 match={ok1}  {_format_diff(s1_outs[1], expected)}")
    assert ok0 and ok1, "PP=2 TP=2 dissected graph diverged from full model"


def _dp_slices(x: torch.Tensor, expected: torch.Tensor, num_dp: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Split ``x`` and ``expected`` into ``num_dp`` disjoint batch slices."""
    xs = list(x.chunk(num_dp, dim=0))
    es = list(expected.chunk(num_dp, dim=0))
    if len(xs) != num_dp or len(es) != num_dp:
        raise ValueError(f"batch size {x.shape[0]} not divisible into {num_dp} DP slices")
    return list(zip(xs, es))


def case_dp2_pp1_tp1(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[DP=2 PP=1 TP=1]  two replicas, single stage each, disjoint batches")
    mapping = build_stage_mapping(model, pp_degree=1)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
    compiled = compiler.compile_stage(0)[0]
    slices = _dp_slices(x, expected, num_dp=2)
    for dp_rank, (xi, ei) in enumerate(slices):
        stage = _load(compiled.blob)  # fresh replica
        out = stage(xi)
        ok = torch.allclose(out, ei, atol=1e-5)
        print(f"  dp_rank={dp_rank} batch={tuple(xi.shape)} match={ok}  {_format_diff(out, ei)}")
        assert ok, f"DP=2 PP=1 TP=1 replica {dp_rank} diverged from full model"


def case_dp2_pp2_tp1(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[DP=2 PP=2 TP=1]  two replicas, each a 2-stage pipeline, disjoint batches")
    mapping = build_stage_mapping(model, pp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=None, tp_degree=1)
    stage_blobs = [compiler.compile_stage(sid)[0].blob for sid in sorted(mapping.stages)]
    slices = _dp_slices(x, expected, num_dp=2)
    for dp_rank, (xi, ei) in enumerate(slices):
        stages = [_load(blob) for blob in stage_blobs]  # fresh replica
        out = _run_pipeline(stages, xi)
        ok = torch.allclose(out, ei, atol=1e-5)
        print(f"  dp_rank={dp_rank} batch={tuple(xi.shape)} match={ok}  {_format_diff(out, ei)}")
        assert ok, f"DP=2 PP=2 TP=1 replica {dp_rank} diverged from full model"


def case_dp2_pp1_tp2(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[DP=2 PP=1 TP=2]  two replicas, each with own TP lockstep simulator")
    mapping = build_stage_mapping(model, pp_degree=1)
    spec = build_tp_spec(model, tp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
    compiled = compiler.compile_stage(0)
    slices = _dp_slices(x, expected, num_dp=2)
    for dp_rank, (xi, ei) in enumerate(slices):
        # Each DP replica gets its own fresh modules AND its own lockstep simulator
        # so the two replicas cannot accidentally share barrier state.
        stages = [_load(compiled[r].blob) for r in range(2)]
        rank_outs = run_lockstep(stages, xi)
        ok0 = torch.allclose(rank_outs[0], ei, atol=1e-5)
        ok1 = torch.allclose(rank_outs[1], ei, atol=1e-5)
        print(
            f"  dp_rank={dp_rank} batch={tuple(xi.shape)} "
            f"tp0_match={ok0} tp1_match={ok1}  {_format_diff(rank_outs[0], ei)}"
        )
        assert ok0 and ok1, f"DP=2 PP=1 TP=2 replica {dp_rank} diverged from full model"


def case_dp2_pp2_tp2(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[DP=2 PP=2 TP=2]  full 3D: DP replicas × PP chain × TP lockstep")
    mapping = build_stage_mapping(model, pp_degree=2)
    spec = build_tp_spec(model, tp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
    stage_blobs = {sid: compiler.compile_stage(sid) for sid in sorted(mapping.stages)}
    slices = _dp_slices(x, expected, num_dp=2)
    for dp_rank, (xi, ei) in enumerate(slices):
        s0 = [_load(stage_blobs[0][r].blob) for r in range(2)]
        s0_outs = run_lockstep(s0, xi)
        boundary = s0_outs[0]  # both ranks see the gathered output; either works
        s1 = [_load(stage_blobs[1][r].blob) for r in range(2)]
        s1_outs = run_lockstep(s1, boundary)
        ok0 = torch.allclose(s1_outs[0], ei, atol=1e-5)
        ok1 = torch.allclose(s1_outs[1], ei, atol=1e-5)
        print(
            f"  dp_rank={dp_rank} batch={tuple(xi.shape)} "
            f"tp0_match={ok0} tp1_match={ok1}  {_format_diff(s1_outs[0], ei)}"
        )
        assert ok0 and ok1, f"DP=2 PP=2 TP=2 replica {dp_rank} diverged from full model"


def main() -> None:
    torch.manual_seed(0)
    model = ToyTransformer(vocab_size=64, hidden_size=32, num_layers=4)
    model.eval()
    # batch=4 so DP=2 gives 2 samples per replica (still cheap).
    x = torch.randint(0, 64, (4, 8))
    with torch.no_grad():
        expected = model(x)
    print(f"Source model: {type(model).__name__}  out={tuple(expected.shape)}")

    with torch.no_grad():
        case_pp1_tp1(model, x, expected)
        case_pp2_tp1(model, x, expected)
        case_pp1_tp2(model, x, expected)
        case_pp2_tp2(model, x, expected)
        case_dp2_pp1_tp1(model, x, expected)
        case_dp2_pp2_tp1(model, x, expected)
        case_dp2_pp1_tp2(model, x, expected)
        case_dp2_pp2_tp2(model, x, expected)

    print("\nAll dissected configurations match the full model. ✓")


if __name__ == "__main__":
    main()
