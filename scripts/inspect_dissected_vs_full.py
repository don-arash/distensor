"""Validate that the dissected (FX-compiled) sandbox model matches the full model.

For each parallel configuration we compile the sandbox ``ToyTransformer``
through ``StageCompiler``, deserialize each stage's blob with
``deserialize_fx_stage``, and compare against the source model's output:

  1. PP=1, TP=1   — single graph; should be bit-equivalent
  2. PP=2, TP=1   — chained PP stages; should be bit-equivalent
  3. PP=1, TP=2   — TP via a real lockstep simulator wired with
                    ``wire_tp_executor``; should be bit-equivalent
  4. PP=2, TP=2   — PP chain + TP lockstep at each stage

The TP cases use a tiny in-process lockstep ``TPSyncExecutor`` stand-in:
each rank runs its forward in a thread and the executor blocks until both
ranks have submitted their tensor for a given ``sync_id``, then returns
the AllGathered concat (or AllReduced sum) to each.

Run via:

    uv run python scripts/inspect_dissected_vs_full.py
"""

from __future__ import annotations

import io
import threading

import torch

from distensor.graph.fx_serde import deserialize_fx_stage
from distensor.graph.tp_ops import wire_tp_executor
from distensor.training.stage_compiler import StageCompiler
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


class _LockstepSimulator:
    """Two-rank in-process TPSyncExecutor stand-in.

    Each rank runs its forward on its own thread; when both have called
    ``allgather`` / ``allreduce`` for the same ``sync_id``, the simulator
    returns the gathered/reduced tensor to both ranks at once.
    """

    def __init__(self, num_ranks: int = 2) -> None:
        self.num_ranks = num_ranks
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._buffers: dict[str, dict[int, torch.Tensor]] = {}

    def _submit(self, sync_id: str, rank: int, tensor: torch.Tensor) -> dict[int, torch.Tensor]:
        with self._cond:
            slot = self._buffers.setdefault(sync_id, {})
            slot[rank] = tensor
            self._cond.notify_all()
            while len(slot) < self.num_ranks:
                self._cond.wait()
            return slot

    def make_executor(self, rank: int) -> _RankExecutor:
        return _RankExecutor(self, rank)


class _RankExecutor:
    def __init__(self, sim: _LockstepSimulator, rank: int) -> None:
        self._sim = sim
        self._rank = rank

    def allgather(self, tensor: torch.Tensor, *, gather_dim: int = -1, sync_id: str) -> torch.Tensor:
        slot = self._sim._submit(sync_id, self._rank, tensor)
        ordered = [slot[r] for r in range(self._sim.num_ranks)]
        return torch.cat(ordered, dim=gather_dim)

    def allreduce(self, tensor: torch.Tensor, *, sync_id: str) -> torch.Tensor:
        slot = self._sim._submit(sync_id, self._rank, tensor)
        out = slot[0].clone()
        for r in range(1, self._sim.num_ranks):
            out = out + slot[r]
        return out


def _run_lockstep(stages_per_rank: list[torch.nn.Module], x: torch.Tensor) -> list[torch.Tensor]:
    """Wire each rank's GraphModule to a shared simulator and run them in parallel."""
    sim = _LockstepSimulator(num_ranks=len(stages_per_rank))
    outputs: list[torch.Tensor | None] = [None] * len(stages_per_rank)

    def run(rank: int) -> None:
        gm = stages_per_rank[rank]
        wire_tp_executor(gm, sim.make_executor(rank), micro_batch_id=0)
        outputs[rank] = gm(x)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(len(stages_per_rank))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(o is not None for o in outputs)
    return outputs  # type: ignore[return-value]


def case_pp1_tp2(model: ToyTransformer, x: torch.Tensor, expected: torch.Tensor) -> None:
    print("\n[PP=1 TP=2]  single stage, column-parallel TP (lockstep)")
    mapping = build_stage_mapping(model, pp_degree=1)
    spec = build_tp_spec(model, tp_degree=2)
    compiler = StageCompiler(model=model, stage_mapping=mapping, tp_spec=spec, tp_degree=2)
    compiled = compiler.compile_stage(0)
    stages = [_load(compiled[r].blob) for r in range(2)]

    rank_outs = _run_lockstep(stages, x)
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
    s0_outs = _run_lockstep(s0_modules, x)
    print(f"  stage0 rank0 hidden: {tuple(s0_outs[0].shape)}")

    # Both ranks of stage 0 see the gathered output (lockstep AllGather), so
    # we can feed either as the boundary tensor for stage 1.
    boundary = s0_outs[0]
    s1_modules = [_load(stage_blobs[1][r].blob) for r in range(2)]
    s1_outs = _run_lockstep(s1_modules, boundary)

    print(f"  stage1 rank0 out: {tuple(s1_outs[0].shape)}  expected: {tuple(expected.shape)}")
    ok0 = torch.allclose(s1_outs[0], expected, atol=1e-5)
    ok1 = torch.allclose(s1_outs[1], expected, atol=1e-5)
    print(f"  rank0 match={ok0}  {_format_diff(s1_outs[0], expected)}")
    print(f"  rank1 match={ok1}  {_format_diff(s1_outs[1], expected)}")
    assert ok0 and ok1, "PP=2 TP=2 dissected graph diverged from full model"


def main() -> None:
    torch.manual_seed(0)
    model = ToyTransformer(vocab_size=64, hidden_size=32, num_layers=4)
    model.eval()
    x = torch.randint(0, 64, (2, 8))  # [batch=2, seq=8]
    with torch.no_grad():
        expected = model(x)
    print(f"Source model: {type(model).__name__}  out={tuple(expected.shape)}")

    with torch.no_grad():
        case_pp1_tp1(model, x, expected)
        case_pp2_tp1(model, x, expected)
        case_pp1_tp2(model, x, expected)
        case_pp2_tp2(model, x, expected)

    print("\nAll dissected configurations match the full model. ✓")


if __name__ == "__main__":
    main()
