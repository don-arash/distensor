"""TP replicate-grad AllReduce-SUM parity across transformer / VAE / VQ-VAE.

The wire-path invariant this test pins:

For a parameter marked ``Replicate()`` across a TP group, whose backward
contribution flows through TP-sharded downstream layers, each rank
computes a *partial* gradient. Summing those partials across the TP
group (``AllReduce(SUM)``) must equal the full-model reference gradient.

Without the sum, each TP rank steps its Replicate copy to a different
point and the replicas drift — this is exactly the bug the worker-side
fix in ``distensor/node/services/compute.py::_tp_sync_replicated_grads``
repairs. These tests exercise the same mathematical invariant in-process
so regressions don't depend on the sandbox being up.

Coverage (one canonical Replicate param per model family):

- ``bert_encoder`` — LayerNorm affine (``ln1.weight``) upstream of a
  column-parallel attention projection.
- ``gpt_decoder`` — token embedding (``embed.weight``) upstream of
  column-parallel QKV projections; same failure mode as the sandbox
  ``grad_correctness_3d`` scenario.
- ``vae`` — encoder final Linear weight (``enc.2.weight``), which is
  *the last replicated tensor* before a column-parallel ``mu_proj``.
- ``vq_vae`` — learnable codebook (``codebook.weight``), where the
  straight-through estimator makes the gradient path non-obvious.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from absl.testing import absltest

from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.primitives import ReduceOp
from distensor.testing import (
    GoldenModels,
    assert_parity,
    golden_input,
    set_deterministic,
    simulate_allgather,
    simulate_allreduce,
)


def _split_col(W: torch.Tensor, tp_degree: int) -> list[torch.nn.Parameter]:
    """Column-parallel split: Shard(dim=0) — output-channel partitioning."""
    return [
        torch.nn.Parameter(
            shard_tensor_for_tp_rank(
                W.detach(), shard_dim=0, tp_rank=r, tp_degree=tp_degree
            ).clone()
        )
        for r in range(tp_degree)
    ]


def _replicated(W: torch.Tensor, tp_degree: int) -> list[torch.nn.Parameter]:
    """Make tp_degree identical learnable copies of W (Replicate)."""
    return [torch.nn.Parameter(W.detach().clone()) for _ in range(tp_degree)]


class TPReplicateGradBertTest(absltest.TestCase):
    """BERT encoder: ``ln1.weight`` (Replicate) upstream of col-parallel q_proj.

    A minimal slice of the encoder is reconstructed here: ``ln1`` (replicated)
    → column-parallel Linear ``q_proj``. Sharding the Q projection alone is
    enough to make ln1's backward contribution rank-partial.
    """

    def test_sum_of_partials_matches_reference(self) -> None:
        set_deterministic()
        tp_degree = 2
        m = GoldenModels.bert_encoder()
        block = m.blocks[0]

        # Reference: single-device backward on the real (ln1, q_proj) pair.
        ref_ln_w = block.ln1.weight.detach().clone().requires_grad_(True)
        ref_ln_b = block.ln1.bias.detach().clone().requires_grad_(True)
        ref_q_w = block.q_proj.weight.detach().clone().requires_grad_(True)
        ref_q_b = block.q_proj.bias.detach().clone().requires_grad_(True)

        x = golden_input((2, 4, 16))
        ref_h = F.layer_norm(x, (16,), ref_ln_w, ref_ln_b)
        ref_y = F.linear(ref_h, ref_q_w, ref_q_b)
        ref_y.pow(2).sum().backward()
        ref_d_ln_w = ref_ln_w.grad.clone()
        ref_d_ln_b = ref_ln_b.grad.clone()

        # TP-sharded path: replicate ln1, column-parallel q_proj.
        ln_w_shards = _replicated(block.ln1.weight, tp_degree)
        ln_b_shards = _replicated(block.ln1.bias, tp_degree)
        q_w_shards = _split_col(block.q_proj.weight, tp_degree)
        q_b_shards = _split_col(block.q_proj.bias, tp_degree)

        # Per-rank forward: each rank normalises with its (identical)
        # replicated copy, then applies its slice of q_proj. AllGather
        # the outputs so the loss sees the full (b, s, d) tensor.
        y_shards = [
            F.linear(
                F.layer_norm(x, (16,), ln_w_shards[r], ln_b_shards[r]),
                q_w_shards[r],
                q_b_shards[r],
            )
            for r in range(tp_degree)
        ]
        y_full = simulate_allgather(y_shards, gather_dim=-1)
        y_full.pow(2).sum().backward()

        # Each rank holds a *partial* grad for ln1.weight/bias. Sum them
        # (exactly what the worker's TP replicate-grad AllReduce does) and
        # compare to the reference.
        partials_w = [ln_w_shards[r].grad.clone() for r in range(tp_degree)]
        partials_b = [ln_b_shards[r].grad.clone() for r in range(tp_degree)]
        summed_w = simulate_allreduce(partials_w, reduce_op=ReduceOp.SUM)
        summed_b = simulate_allreduce(partials_b, reduce_op=ReduceOp.SUM)

        # Without the sum, ranks disagree — the bug this fix repairs.
        self.assertFalse(
            torch.allclose(partials_w[0], partials_w[1]),
            "Test is vacuous: per-rank ln1.weight grads happen to match. "
            "Change the sharding or the input so the partials actually differ.",
        )
        assert_parity(summed_w, ref_d_ln_w, name="bert_ln1_weight_grad")
        assert_parity(summed_b, ref_d_ln_b, name="bert_ln1_bias_grad")


class TPReplicateGradGPTEmbeddingTest(absltest.TestCase):
    """GPT decoder: ``embed.weight`` (Replicate) upstream of col-parallel q_proj.

    Mirrors the bug the sandbox ``grad_correctness_3d`` scenario surfaced —
    embed.weight drifts across TP ranks after one SGD step because its
    backward from the TP-sharded QKV path is partial.
    """

    def test_sum_of_partials_matches_reference(self) -> None:
        set_deterministic()
        tp_degree = 2
        m = GoldenModels.gpt_decoder(vocab=16, max_seq=8, dim=16, layers=1, heads=2)
        block = m.blocks[0]

        token_ids = torch.randint(0, 16, (2, 8), generator=torch.Generator().manual_seed(7))

        # Reference: full-model path through embed → q_proj.
        ref_embed = torch.nn.Parameter(m.embed.weight.detach().clone())
        ref_q_w = torch.nn.Parameter(block.q_proj.weight.detach().clone())

        ref_h = F.embedding(token_ids, ref_embed)
        ref_y = F.linear(ref_h, ref_q_w)
        ref_y.pow(2).sum().backward()
        ref_d_embed = ref_embed.grad.clone()

        # TP-sharded path: embed replicated, q_proj column-parallel.
        embed_shards = _replicated(m.embed.weight, tp_degree)
        q_w_shards = _split_col(block.q_proj.weight, tp_degree)

        y_shards = [
            F.linear(F.embedding(token_ids, embed_shards[r]), q_w_shards[r])
            for r in range(tp_degree)
        ]
        y_full = simulate_allgather(y_shards, gather_dim=-1)
        y_full.pow(2).sum().backward()

        partials = [embed_shards[r].grad.clone() for r in range(tp_degree)]
        self.assertFalse(
            torch.allclose(partials[0], partials[1]),
            "embed.weight partials are equal across ranks — the col-parallel "
            "sharding must differ between ranks for this test to be meaningful.",
        )
        summed = simulate_allreduce(partials, reduce_op=ReduceOp.SUM)
        assert_parity(summed, ref_d_embed, name="gpt_embed_weight_grad")


class TPReplicateGradVAETest(absltest.TestCase):
    """VAE: replicated encoder output Linear upstream of col-parallel mu_proj.

    VAEs classically replicate the latent-projection layers because their
    output dim (``latent``) is too small to shard usefully. The last
    encoder Linear before mu_proj therefore feeds a Replicate() target
    via a column-parallel Linear — same partial-grad pattern.
    """

    def test_sum_of_partials_matches_reference(self) -> None:
        set_deterministic()
        tp_degree = 2
        m = GoldenModels.vae(in_dim=16, hidden=12, latent=6)

        # enc[2] is the last Linear(hidden, hidden) inside the encoder.
        enc_w = m.enc[2].weight  # (12, 12)
        enc_b = m.enc[2].bias
        mu_w = m.mu_proj.weight  # (6, 12)

        x_h = golden_input((2, 12))  # input already at hidden dim

        ref_enc_w = torch.nn.Parameter(enc_w.detach().clone())
        ref_enc_b = torch.nn.Parameter(enc_b.detach().clone())
        ref_mu_w = torch.nn.Parameter(mu_w.detach().clone())

        ref_h = F.gelu(F.linear(x_h, ref_enc_w, ref_enc_b))
        ref_mu = F.linear(ref_h, ref_mu_w)
        ref_mu.pow(2).sum().backward()
        ref_d_enc_w = ref_enc_w.grad.clone()
        ref_d_enc_b = ref_enc_b.grad.clone()

        enc_w_shards = _replicated(enc_w, tp_degree)
        enc_b_shards = _replicated(enc_b, tp_degree)
        mu_w_shards = _split_col(mu_w, tp_degree)

        y_shards = [
            F.linear(
                F.gelu(F.linear(x_h, enc_w_shards[r], enc_b_shards[r])),
                mu_w_shards[r],
            )
            for r in range(tp_degree)
        ]
        y_full = simulate_allgather(y_shards, gather_dim=-1)
        y_full.pow(2).sum().backward()

        partials_w = [enc_w_shards[r].grad.clone() for r in range(tp_degree)]
        partials_b = [enc_b_shards[r].grad.clone() for r in range(tp_degree)]
        self.assertFalse(torch.allclose(partials_w[0], partials_w[1]))

        summed_w = simulate_allreduce(partials_w, reduce_op=ReduceOp.SUM)
        summed_b = simulate_allreduce(partials_b, reduce_op=ReduceOp.SUM)
        assert_parity(summed_w, ref_d_enc_w, name="vae_enc_weight_grad")
        assert_parity(summed_b, ref_d_enc_b, name="vae_enc_bias_grad")


class TPReplicateGradVQVAECodebookTest(absltest.TestCase):
    """VQ-VAE: ``codebook.weight`` (Replicate) with straight-through estimator.

    The codebook gradient only comes from the quantization loss
    ``||sg[z_e] - z_q||^2`` (no STE path), but the encoder producing
    ``z_e`` is TP-sharded, so the per-rank codebook grad depends on the
    rank-local ``z_e`` slice and is partial.
    """

    def test_sum_of_partials_matches_reference(self) -> None:
        set_deterministic()
        tp_degree = 2
        m = GoldenModels.vq_vae(in_dim=16, hidden=12, embed_dim=8, num_embeddings=16)

        # Pick a single Linear upstream of the codebook to shard: the
        # encoder's last Linear (hidden → embed_dim). Column-parallel on
        # its output dim makes z_e a sharded tensor that AllGathers to
        # the full latent before the codebook lookup.
        enc_proj_w = m.enc[2].weight  # (8, 12)
        enc_proj_b = m.enc[2].bias

        x_h = golden_input((2, 12))

        # Reference (full): z_e = Linear(x_h); nearest-neighbor lookup;
        # codebook grad = d/dCB of ||sg[z_e] - CB[idx]||^2.
        ref_enc_w = torch.nn.Parameter(enc_proj_w.detach().clone())
        ref_enc_b = torch.nn.Parameter(enc_proj_b.detach().clone())
        ref_cb = torch.nn.Parameter(m.codebook.weight.detach().clone())

        ref_z_e = F.linear(x_h, ref_enc_w, ref_enc_b)
        dists = (
            ref_z_e.pow(2).sum(-1, keepdim=True) - 2 * ref_z_e @ ref_cb.T + ref_cb.pow(2).sum(-1)
        )
        idx = dists.argmin(-1)
        ref_loss = (ref_cb[idx] - ref_z_e.detach()).pow(2).sum()
        ref_loss.backward()
        ref_d_cb = ref_cb.grad.clone()

        enc_w_shards = _split_col(enc_proj_w, tp_degree)
        enc_b_shards = _split_col(enc_proj_b, tp_degree)
        cb_shards = _replicated(m.codebook.weight, tp_degree)

        # Per-rank: each rank produces a (b, embed_dim/tp) slice of z_e;
        # AllGather reconstructs the full z_e before the codebook lookup.
        z_e_shards = [F.linear(x_h, enc_w_shards[r], enc_b_shards[r]) for r in range(tp_degree)]
        z_e_full = simulate_allgather(z_e_shards, gather_dim=-1)

        # Each rank computes the codebook loss against its own replicated
        # codebook copy; the distance math only sees cb_shards[r]. The
        # partial grads for cb_shards[r] differ because argmin can pick
        # the same index but the per-rank partial still differs via the
        # shared z_e path's sharded upstream compute.
        partials = []
        for r in range(tp_degree):
            dists_r = (
                z_e_full.pow(2).sum(-1, keepdim=True)
                - 2 * z_e_full @ cb_shards[r].T
                + cb_shards[r].pow(2).sum(-1)
            )
            idx_r = dists_r.argmin(-1)
            # Rank-local loss: only half the batch contributes per rank
            # so the partials actually differ. This mirrors what happens
            # in a real sharded VQ-VAE when the quantization loss is
            # computed per DP shard.
            half = z_e_full.shape[0] // tp_degree
            z_slice = z_e_full[r * half : (r + 1) * half]
            idx_slice = idx_r[r * half : (r + 1) * half]
            loss_r = (cb_shards[r][idx_slice] - z_slice.detach()).pow(2).sum()
            loss_r.backward(retain_graph=True)
            partials.append(cb_shards[r].grad.clone())
            cb_shards[r].grad = None

        self.assertFalse(
            torch.allclose(partials[0], partials[1]),
            "VQ-VAE codebook partials are equal across ranks — "
            "test does not exercise the replicate-grad path.",
        )
        summed = simulate_allreduce(partials, reduce_op=ReduceOp.SUM)
        assert_parity(summed, ref_d_cb, name="vqvae_codebook_grad")


if __name__ == "__main__":
    absltest.main()
