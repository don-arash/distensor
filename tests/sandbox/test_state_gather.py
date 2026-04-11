"""Unit tests for sandbox.state_gather.reconstruct_state_dict.

Covers the pure merge logic with synthetic worker states — no Docker, no
real workers. The I/O side of ``gather_post_step_state`` is exercised only
by running the ``grad_correctness`` scenario in the sandbox.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding import Replicate, Shard, ShardingSpec
from sandbox.state_gather import (
    _sanitize,
    reconstruct_state_dict,
)


class _Tiny(nn.Module):
    """Source model whose named_parameters() drive reconstruction."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8, bias=False)
        self.layer = nn.Linear(8, 4, bias=False)
        self.head = nn.Linear(4, 8, bias=False)


def _coord_state(
    params: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Wrap a dict of source-named params into stage-side sanitized form."""
    return {_sanitize(name): tensor for name, tensor in params.items()}


class ReconstructSingleReplicaTest(absltest.TestCase):
    """dp=1, tp=1, pp=1 — the trivial pass-through case."""

    def test_identity_reconstruction(self) -> None:
        torch.manual_seed(0)
        model = _Tiny()
        expected = {name: p.detach().clone() for name, p in model.named_parameters()}

        worker_states = {
            (0, 0, 0): _coord_state(expected),
        }
        result = reconstruct_state_dict(
            worker_states=worker_states,
            source_model=model,
            tp_spec=None,
            dp_degree=1,
            tp_degree=1,
            pp_degree=1,
        )
        self.assertEqual(set(result.keys()), set(expected.keys()))
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(result[name], tensor), msg=name)


class ReconstructPPUnionTest(absltest.TestCase):
    """Two PP stages each own a disjoint subset of the source params."""

    def test_two_stages_merge_by_source_name(self) -> None:
        torch.manual_seed(1)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        stage0_params = {k: v for k, v in full.items() if k.startswith("embed")}
        stage1_params = {
            k: v for k, v in full.items() if not k.startswith("embed")
        }

        worker_states = {
            (0, 0, 0): _coord_state(stage0_params),
            (0, 0, 1): _coord_state(stage1_params),
        }
        result = reconstruct_state_dict(
            worker_states=worker_states,
            source_model=model,
            tp_spec=None,
            dp_degree=1,
            tp_degree=1,
            pp_degree=2,
        )
        for name, tensor in full.items():
            self.assertTrue(torch.equal(result[name], tensor), msg=name)


class ReconstructTPShardTest(absltest.TestCase):
    """TP=2 with a column-parallel head — reconstruct via concat."""

    def test_tp_concat_along_declared_dim(self) -> None:
        torch.manual_seed(2)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        spec = ShardingSpec(
            {
                "head.weight": Shard(dim=0),  # split output rows across TP ranks
                "embed.weight": Replicate(),
                "layer.weight": Replicate(),
            }
        )

        # Split the head row-wise across two TP ranks.
        head = full["head.weight"]
        head_tp0, head_tp1 = head.chunk(2, dim=0)

        rank0_params = {
            "embed.weight": full["embed.weight"],
            "layer.weight": full["layer.weight"],
            "head.weight": head_tp0,
        }
        rank1_params = {
            "embed.weight": full["embed.weight"],
            "layer.weight": full["layer.weight"],
            "head.weight": head_tp1,
        }
        worker_states = {
            (0, 0, 0): _coord_state(rank0_params),
            (0, 1, 0): _coord_state(rank1_params),
        }
        result = reconstruct_state_dict(
            worker_states=worker_states,
            source_model=model,
            tp_spec=spec,
            dp_degree=1,
            tp_degree=2,
            pp_degree=1,
        )
        self.assertTrue(torch.equal(result["head.weight"], head))
        self.assertTrue(torch.equal(result["embed.weight"], full["embed.weight"]))
        self.assertTrue(torch.equal(result["layer.weight"], full["layer.weight"]))

    def test_replicated_param_mismatch_raises(self) -> None:
        torch.manual_seed(3)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        spec = ShardingSpec(
            {
                "head.weight": Replicate(),
                "embed.weight": Replicate(),
                "layer.weight": Replicate(),
            }
        )
        rank0 = dict(full)
        rank1 = dict(full)
        # Poison rank1 so replicate broadcast appears broken.
        rank1["head.weight"] = rank1["head.weight"] + 1.0

        worker_states = {
            (0, 0, 0): _coord_state(rank0),
            (0, 1, 0): _coord_state(rank1),
        }
        with self.assertRaisesRegex(ConfigurationError, "replicated param"):
            reconstruct_state_dict(
                worker_states=worker_states,
                source_model=model,
                tp_spec=spec,
                dp_degree=1,
                tp_degree=2,
                pp_degree=1,
            )


class ReconstructDPVerifyTest(absltest.TestCase):
    """DP=2 — every replica must hold identical post-step weights."""

    def test_matching_dp_replicas_pass(self) -> None:
        torch.manual_seed(4)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        worker_states = {
            (0, 0, 0): _coord_state(full),
            (1, 0, 0): _coord_state(full),
        }
        result = reconstruct_state_dict(
            worker_states=worker_states,
            source_model=model,
            tp_spec=None,
            dp_degree=2,
            tp_degree=1,
            pp_degree=1,
        )
        for name, tensor in full.items():
            self.assertTrue(torch.equal(result[name], tensor), msg=name)

    def test_diverged_dp_replicas_raise(self) -> None:
        torch.manual_seed(5)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        replica1 = {k: v.clone() for k, v in full.items()}
        replica1["layer.weight"] = replica1["layer.weight"] + 1e-3

        worker_states = {
            (0, 0, 0): _coord_state(full),
            (1, 0, 0): _coord_state(replica1),
        }
        with self.assertRaisesRegex(ConfigurationError, "DP replicas disagree"):
            reconstruct_state_dict(
                worker_states=worker_states,
                source_model=model,
                tp_spec=None,
                dp_degree=2,
                tp_degree=1,
                pp_degree=1,
            )


class ReconstructFull3DTest(absltest.TestCase):
    """DP=2 x TP=2 x PP=2 end-to-end merge with a mixed-sharding spec."""

    def test_dp2_tp2_pp2(self) -> None:
        torch.manual_seed(6)
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}

        spec = ShardingSpec(
            {
                "embed.weight": Shard(dim=0),
                "layer.weight": Replicate(),
                "head.weight": Shard(dim=0),
            }
        )

        embed_tp0, embed_tp1 = full["embed.weight"].chunk(2, dim=0)
        head_tp0, head_tp1 = full["head.weight"].chunk(2, dim=0)

        stage0_tp0 = {"embed.weight": embed_tp0}
        stage0_tp1 = {"embed.weight": embed_tp1}
        stage1_tp0 = {
            "layer.weight": full["layer.weight"],
            "head.weight": head_tp0,
        }
        stage1_tp1 = {
            "layer.weight": full["layer.weight"],
            "head.weight": head_tp1,
        }

        worker_states = {}
        for dp in (0, 1):
            worker_states[(dp, 0, 0)] = _coord_state(stage0_tp0)
            worker_states[(dp, 1, 0)] = _coord_state(stage0_tp1)
            worker_states[(dp, 0, 1)] = _coord_state(stage1_tp0)
            worker_states[(dp, 1, 1)] = _coord_state(stage1_tp1)

        result = reconstruct_state_dict(
            worker_states=worker_states,
            source_model=model,
            tp_spec=spec,
            dp_degree=2,
            tp_degree=2,
            pp_degree=2,
        )
        for name, tensor in full.items():
            self.assertTrue(
                torch.equal(result[name], tensor),
                msg=f"{name}: max|Δ|={(result[name] - tensor).abs().max().item():.3e}",
            )


class ReconstructFailureModesTest(absltest.TestCase):

    def test_missing_stage_raises(self) -> None:
        model = _Tiny()
        worker_states = {
            (0, 0, 0): _coord_state(
                {
                    "embed.weight": torch.zeros(8, 8),
                    "layer.weight": torch.zeros(4, 8),
                    # head.weight intentionally missing
                }
            ),
        }
        with self.assertRaisesRegex(ConfigurationError, "head.weight.*not found"):
            reconstruct_state_dict(
                worker_states=worker_states,
                source_model=model,
                tp_spec=None,
                dp_degree=1,
                tp_degree=1,
                pp_degree=1,
            )

    def test_missing_tp_rank_raises(self) -> None:
        model = _Tiny()
        full = {name: p.detach().clone() for name, p in model.named_parameters()}
        spec = ShardingSpec(
            {
                "embed.weight": Replicate(),
                "layer.weight": Replicate(),
                "head.weight": Replicate(),
            }
        )
        worker_states = {
            (0, 0, 0): _coord_state(full),
            # (0, 1, 0) intentionally missing despite tp_degree=2
        }
        with self.assertRaisesRegex(ConfigurationError, "missing worker state"):
            reconstruct_state_dict(
                worker_states=worker_states,
                source_model=model,
                tp_spec=spec,
                dp_degree=1,
                tp_degree=2,
                pp_degree=1,
            )


if __name__ == "__main__":
    absltest.main()
