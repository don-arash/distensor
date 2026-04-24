"""ZeRO-3 algorithmic parity: sharded params + grads == classical DP.

Zero3ShardHandle's P2P callbacks make it awkward to drive in-process, so
this test validates the numerical claim *at the algorithm level*:

    flatten params → chunk per rank → AllGather before forward →
    backward → flatten grads → ReduceScatter(SUM)/dp_degree →
    local optimizer step on the shard

Done correctly, the global post-step parameters must bit-match (within
fp32 tolerance) a single-device Adam step on the full batch. If they do,
the primitives underpinning ZeRO-3 (``ring_allgather`` and
``ring_reducescatter``) are wired correctly and the scheme introduces no
numerical drift beyond reduction-order noise.

This closes the gap called out in ``tests/optim/test_zero3.py`` which
only validates structural shard allocation, not numerical correctness.
"""

from __future__ import annotations

import torch
from absl.testing import absltest

from distensor.primitives import ReduceOp
from distensor.testing import (
    GoldenModels,
    assert_parity,
    golden_input,
    simulate_allgather,
    simulate_reducescatter,
)

_LR = 1e-2
_ADAM_BETAS = (0.9, 0.999)
_ADAM_EPS = 1e-8


def _flatten_params(model: torch.nn.Module) -> tuple[torch.Tensor, list[tuple[str, tuple[int, ...], int, int]]]:
    """Flatten all params in stable (sorted name) order.

    Returns:
        (flat, specs) where each spec is (name, shape, start, end) so the
        flat buffer can be reassembled back into per-param tensors.
    """
    items = sorted(model.named_parameters(), key=lambda kv: kv[0])
    flat_parts: list[torch.Tensor] = []
    specs: list[tuple[str, tuple[int, ...], int, int]] = []
    offset = 0
    for name, p in items:
        flat = p.detach().flatten()
        specs.append((name, tuple(p.shape), offset, offset + flat.numel()))
        flat_parts.append(flat)
        offset += flat.numel()
    return torch.cat(flat_parts), specs


def _unflatten_into(
    model: torch.nn.Module,
    flat: torch.Tensor,
    specs: list[tuple[str, tuple[int, ...], int, int]],
) -> None:
    """Write values from ``flat`` back into the model's parameters in-place."""
    params = dict(model.named_parameters())
    for name, shape, start, end in specs:
        params[name].data.copy_(flat[start:end].view(shape))


def _pad_to_multiple(flat: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    """Right-pad ``flat`` with zeros so its size divides ``multiple``.

    Returns the padded tensor and the pad count so the caller can trim
    after reassembly.
    """
    remainder = flat.numel() % multiple
    if remainder == 0:
        return flat, 0
    pad = multiple - remainder
    return torch.cat([flat, flat.new_zeros(pad)]), pad


class Zero3ParityTest(absltest.TestCase):
    def test_adam_step_matches_single_device(self) -> None:
        dp_degree = 4
        global_batch = golden_input((8, 16))

        # --- Reference: single-device Adam step on the full batch.
        ref_model = GoldenModels.mlp_16x6()
        ref_opt = torch.optim.Adam(
            ref_model.parameters(), lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS
        )
        ref_opt.zero_grad()
        ref_model(global_batch).pow(2).sum().backward()
        ref_opt.step()
        ref_state = {n: p.detach().clone() for n, p in ref_model.named_parameters()}

        # --- ZeRO-3 algorithmic path.
        # 1. Each rank holds a chunk of the flat param buffer.
        z3_models = [GoldenModels.mlp_16x6() for _ in range(dp_degree)]
        flat0, specs = _flatten_params(z3_models[0])
        flat0_padded, pad = _pad_to_multiple(flat0, dp_degree)
        full_size = flat0_padded.numel()
        shard_size = full_size // dp_degree
        # Rank r owns flat[r*shard_size : (r+1)*shard_size].
        local_shards = [
            flat0_padded[r * shard_size : (r + 1) * shard_size].clone()
            for r in range(dp_degree)
        ]

        # Each rank runs its own local optimizer on its shard.
        shard_params = [torch.nn.Parameter(s) for s in local_shards]
        shard_opts = [
            torch.optim.Adam([p], lr=_LR, betas=_ADAM_BETAS, eps=_ADAM_EPS)
            for p in shard_params
        ]

        # 2. Pre-forward AllGather: reconstruct full flat buffer on every rank.
        gathered = simulate_allgather([p.detach() for p in shard_params], gather_dim=0)
        gathered_unpadded = gathered[:-pad] if pad else gathered

        # Write gathered values back into every replica's parameters.
        for m in z3_models:
            _unflatten_into(m, gathered_unpadded, specs)

        # 3. Per-rank forward+backward on disjoint batch slices. Scale loss
        # so the sum over ranks equals the reference's full-batch sum.
        slices = torch.chunk(global_batch, dp_degree, dim=0)
        for m, x in zip(z3_models, slices, strict=True):
            for p in m.parameters():
                if p.grad is not None:
                    p.grad = None
            (m(x).pow(2).sum() * dp_degree).backward()

        # 4. ReduceScatter(SUM) of flattened grads / dp_degree → each rank's
        # gradient shard matches 1/n of the reference's grad.
        full_grads = []
        for m in z3_models:
            items = sorted(m.named_parameters(), key=lambda kv: kv[0])
            flat_g = torch.cat([p.grad.flatten() for _, p in items])
            flat_g_padded, _ = _pad_to_multiple(flat_g, dp_degree)
            full_grads.append(flat_g_padded)
        grad_chunks = simulate_reducescatter(full_grads, reduce_op=ReduceOp.SUM)
        grad_chunks = [g / dp_degree for g in grad_chunks]

        # 5. Local Adam step on each shard.
        for p, opt, g in zip(shard_params, shard_opts, grad_chunks, strict=True):
            p.grad = g.clone()
            opt.step()

        # 6. AllGather the updated shards and compare against the reference.
        updated = simulate_allgather([p.detach() for p in shard_params], gather_dim=0)
        if pad:
            updated = updated[:-pad]
        updated_model = GoldenModels.mlp_16x6()
        _unflatten_into(updated_model, updated, specs)

        for name, p in updated_model.named_parameters():
            assert_parity(p, ref_state[name], name=f"zero3_{name}")


if __name__ == "__main__":
    absltest.main()
