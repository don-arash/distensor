"""Tests for tensor sharding presets and apply helpers."""

import torch
from absl.testing import absltest

from distensor.nn.sharding.apply import apply_tp_spec_to_state_dict, shard_tensor_for_tp_rank
from distensor.nn.sharding.presets import MODEL_PATTERNS, build_tp_spec
from distensor.nn.sharding.tensor_spec import Replicate, Shard


class PresetSpecTest(absltest.TestCase):
    """Tests for TensorParallelSpec presets."""

    def test_llama_q_proj(self) -> None:
        spec = build_tp_spec("llama")
        shard_spec = spec.get_spec_for_param("layers.0.self_attn.q_proj.weight")
        self.assertIsInstance(shard_spec, Shard)
        self.assertEqual(shard_spec.dim, 0)

    def test_llama_o_proj(self) -> None:
        spec = build_tp_spec("llama")
        shard_spec = spec.get_spec_for_param("layers.15.self_attn.o_proj.weight")
        self.assertIsInstance(shard_spec, Shard)
        self.assertEqual(shard_spec.dim, 1)

    def test_llama_norm_replicate(self) -> None:
        spec = build_tp_spec("llama")
        shard_spec = spec.get_spec_for_param("layers.0.input_layernorm.weight")
        self.assertIsInstance(shard_spec, Replicate)

    def test_unknown_model_type(self) -> None:
        with self.assertRaises(ValueError):
            build_tp_spec("unknown_model")

    def test_model_patterns_present(self) -> None:
        expected = {"llama", "mistral", "gpt2", "falcon", "phi"}
        self.assertTrue(expected.issubset(set(MODEL_PATTERNS.keys())))


class ApplyShardingTest(absltest.TestCase):
    """Tests for tensor sharding helpers."""

    def test_shard_tensor_dim0(self) -> None:
        tensor = torch.arange(8).view(4, 2)
        shard = shard_tensor_for_tp_rank(tensor, shard_dim=0, tp_rank=1, tp_degree=2)
        self.assertTrue(torch.equal(shard, tensor[2:4]))

    def test_shard_tensor_dim1(self) -> None:
        tensor = torch.arange(8).view(2, 4)
        shard = shard_tensor_for_tp_rank(tensor, shard_dim=1, tp_rank=1, tp_degree=2)
        self.assertTrue(torch.equal(shard, tensor[:, 2:4]))

    def test_apply_tp_spec_to_state_dict(self) -> None:
        spec = build_tp_spec("llama")
        state = {
            "layers.0.self_attn.q_proj.weight": torch.arange(8).view(4, 2),
            "layers.0.input_layernorm.weight": torch.ones(4),
        }
        sharded = apply_tp_spec_to_state_dict(state, spec, tp_rank=1, tp_degree=2)
        self.assertEqual(sharded["layers.0.self_attn.q_proj.weight"].shape, (2, 2))
        self.assertTrue(torch.equal(sharded["layers.0.input_layernorm.weight"], torch.ones(4)))


if __name__ == "__main__":
    absltest.main()

