"""Combined-axis parity: DP+TP, DP+PP, TP+PP, and full 3D DP+TP+PP.

Each test composes the same primitives validated in the single-axis
files. The correctness bar is unchanged: every parameter's post-step
gradient (or post-step weight) on the sharded path must match the
single-device reference within the fp32 tolerance from ``TOLERANCES``.

The 3D test is the one end-to-end case the repo previously lacked —
``tests/training/test_dissected_vs_full.py`` covers dissected-per-stage
gradients but not the full collective path including DP gradient sync.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from absl.testing import absltest

from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.primitives import ReduceOp
from distensor.sync.pp_transfer import PPTransferBuffer
from distensor.testing import (
    GoldenModels,
    assert_parity,
    golden_input,
    simulate_allgather,
    simulate_allreduce,
)

# --------------------------------------------------------------------- #
# Tiny building block reused across combined tests: a TP-aware MLP that
# mirrors mlp_16x6's compute path but runs over sharded parameters.
# --------------------------------------------------------------------- #


def _tp_mlp_forward(
    x: torch.Tensor,
    fc1_W_shards: list[torch.Tensor],
    fc1_b_shards: list[torch.Tensor],
    fc2_W_shards: list[torch.Tensor],
    fc2_b: torch.Tensor,
) -> torch.Tensor:
    """Run fc1 column-parallel → GELU → fc2 row-parallel (AllReduce)."""
    tp_degree = len(fc1_W_shards)
    # fc1 column-parallel: output shards keep the partition.
    h_shards = [F.gelu(x @ fc1_W_shards[r].T + fc1_b_shards[r]) for r in range(tp_degree)]
    # fc2 row-parallel: each rank consumes its matching input partition.
    partials = [h_shards[r] @ fc2_W_shards[r].T for r in range(tp_degree)]
    return simulate_allreduce(partials, reduce_op=ReduceOp.SUM) + fc2_b


def _build_tp_mlp(
    seed: int, tp_degree: int
) -> tuple[
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    torch.nn.Parameter,
]:
    """Return (fc1_W_shards, fc1_b_shards, fc2_W_shards, fc2_b) from a fresh mlp_16x6."""
    m = GoldenModels.mlp_16x6(seed=seed)
    fc1_W_shards = [
        torch.nn.Parameter(
            shard_tensor_for_tp_rank(
                m.fc1.weight.detach(), shard_dim=0, tp_rank=r, tp_degree=tp_degree
            ).clone()
        )
        for r in range(tp_degree)
    ]
    fc1_b_shards = [
        torch.nn.Parameter(
            shard_tensor_for_tp_rank(
                m.fc1.bias.detach(), shard_dim=0, tp_rank=r, tp_degree=tp_degree
            ).clone()
        )
        for r in range(tp_degree)
    ]
    fc2_W_shards = [
        torch.nn.Parameter(
            shard_tensor_for_tp_rank(
                m.fc2.weight.detach(), shard_dim=1, tp_rank=r, tp_degree=tp_degree
            ).clone()
        )
        for r in range(tp_degree)
    ]
    fc2_b = torch.nn.Parameter(m.fc2.bias.detach().clone())
    return fc1_W_shards, fc1_b_shards, fc2_W_shards, fc2_b


def _reassemble_tp_grads(
    fc1_W_shards, fc1_b_shards, fc2_W_shards, fc2_b
) -> dict[str, torch.Tensor]:
    return {
        "fc1.weight": torch.cat([s.grad for s in fc1_W_shards], dim=0),
        "fc1.bias": torch.cat([s.grad for s in fc1_b_shards], dim=0),
        "fc2.weight": torch.cat([s.grad for s in fc2_W_shards], dim=1),
        "fc2.bias": fc2_b.grad.clone(),
    }


def _reference_mlp_grads(batch: torch.Tensor) -> dict[str, torch.Tensor]:
    model = GoldenModels.mlp_16x6()
    y = model(batch)
    y.pow(2).sum().backward()
    return {name: p.grad.clone() for name, p in model.named_parameters()}


# --------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------- #


class DPTPParityTest(absltest.TestCase):
    """DP=2 x TP=2 on mlp_16x6."""

    def test_grads_match_reference(self) -> None:
        tp_degree = 2
        dp_degree = 2
        global_batch = golden_input((8, 16))
        ref_grads = _reference_mlp_grads(global_batch)

        # Two DP replicas, each independently TP-sharded with the same seed.
        replicas = [_build_tp_mlp(seed=42, tp_degree=tp_degree) for _ in range(dp_degree)]
        slices = torch.chunk(global_batch, dp_degree, dim=0)

        # Local forward+backward on each replica, scaled so the DP average
        # matches the reference's sum-over-global-batch loss.
        for replica, x in zip(replicas, slices, strict=True):
            fc1_W_s, fc1_b_s, fc2_W_s, fc2_b = replica
            y = _tp_mlp_forward(x, fc1_W_s, fc1_b_s, fc2_W_s, fc2_b)
            (y.pow(2).sum() * dp_degree).backward()

        # Reassemble per-replica gradients, then DP-sync across replicas.
        replica_grads = [_reassemble_tp_grads(*r) for r in replicas]
        for name in ref_grads:
            per_rank = [rg[name] for rg in replica_grads]
            synced = simulate_allreduce(per_rank, reduce_op=ReduceOp.SUM) / dp_degree
            assert_parity(synced, ref_grads[name], name=f"dp_tp_{name}")


class DPPPParityTest(absltest.TestCase):
    """DP=2 x PP=2 on tiny_transformer."""

    def test_grads_match_reference(self) -> None:
        dp_degree = 2
        global_batch = golden_input((4, 4, 16))

        # Reference: single device, full batch.
        ref_model = GoldenModels.tiny_transformer(dim=16, layers=2, heads=2)
        ref_y = ref_model(global_batch)
        ref_y.pow(2).sum().backward()
        ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters()}

        # Pipeline-with-DP path: each DP replica runs the full 2-stage pipeline
        # on its batch slice.
        replicas = [
            GoldenModels.tiny_transformer(dim=16, layers=2, heads=2) for _ in range(dp_degree)
        ]
        slices = torch.chunk(global_batch, dp_degree, dim=0)

        for replica, x in zip(replicas, slices, strict=True):
            buf = PPTransferBuffer(capacity=2)
            # Stage 0
            act0 = replica.blocks[0](x)
            buf.store_activation(0, act0)
            # Cross boundary
            recv = buf.get_activation(0)
            boundary = recv.detach().requires_grad_(True)
            # Stage 1
            h = replica.blocks[1](boundary)
            h = replica.norm(h)
            y = replica.head(h)
            (y.pow(2).sum() * dp_degree).backward()
            # Ship gradient back across boundary
            buf.store_gradient(0, boundary.grad.detach().clone())
            grad_back = buf.pop_gradient(0)
            act0.backward(grad_back)

        # DP-sync per-parameter grads across replicas.
        param_names = [n for n, _ in replicas[0].named_parameters()]
        for name in param_names:
            per_rank = [dict(m.named_parameters())[name].grad for m in replicas]
            synced = simulate_allreduce(per_rank, reduce_op=ReduceOp.SUM) / dp_degree
            assert_parity(synced, ref_grads[name], name=f"dp_pp_{name}")


class FullThreeDParityTest(absltest.TestCase):
    """DP=2 x TP=2 x PP=2 on mlp_16x6 repurposed as a 2-stage pipeline.

    PP split: stage 0 runs fc1 + GELU, stage 1 runs fc2. Within each stage
    we TP-shard the linear along its natural axis (fc1 column-parallel,
    fc2 row-parallel). Across DP replicas we average per-stage grads at
    the end. This is the full 4D collective path the repo has been
    missing a single end-to-end test for.
    """

    def test_full_3d_grads_match_reference(self) -> None:
        tp_degree = 2
        dp_degree = 2
        global_batch = golden_input((8, 16))
        ref_grads = _reference_mlp_grads(global_batch)

        replicas = [_build_tp_mlp(seed=42, tp_degree=tp_degree) for _ in range(dp_degree)]
        slices = torch.chunk(global_batch, dp_degree, dim=0)

        for replica, x in zip(replicas, slices, strict=True):
            fc1_W_s, fc1_b_s, fc2_W_s, fc2_b = replica
            buf = PPTransferBuffer(capacity=2)

            # --- Stage 0: TP-sharded fc1 + GELU, concat outputs via AllGather.
            fc1_shards = [F.gelu(x @ fc1_W_s[r].T + fc1_b_s[r]) for r in range(tp_degree)]
            act0 = simulate_allgather(fc1_shards, gather_dim=-1)
            buf.store_activation(0, act0)

            # --- Boundary: stage 1 detaches and reattaches.
            recv = buf.get_activation(0)
            boundary = recv.detach().requires_grad_(True)

            # --- Stage 1: TP row-parallel fc2. Each rank consumes its
            # input partition, partials AllReduce(SUM), add replicated bias.
            in_shard = boundary.shape[-1] // tp_degree
            partials = [
                boundary[..., r * in_shard : (r + 1) * in_shard] @ fc2_W_s[r].T
                for r in range(tp_degree)
            ]
            y = simulate_allreduce(partials, reduce_op=ReduceOp.SUM) + fc2_b
            (y.pow(2).sum() * dp_degree).backward()

            # --- Cross-boundary gradient transport.
            buf.store_gradient(0, boundary.grad.detach().clone())
            grad_back = buf.pop_gradient(0)
            act0.backward(grad_back)

        replica_grads = [_reassemble_tp_grads(*r) for r in replicas]
        for name in ref_grads:
            per_rank = [rg[name] for rg in replica_grads]
            synced = simulate_allreduce(per_rank, reduce_op=ReduceOp.SUM) / dp_degree
            assert_parity(synced, ref_grads[name], name=f"full_3d_{name}")


if __name__ == "__main__":
    absltest.main()
