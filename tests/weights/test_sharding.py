"""Tests for tensor sharding logic."""

import torch
from absl.testing import absltest

from distensor.weights.sharding import (
    MODEL_SHARD_RULES,
    ShardDim,
    ShardSpec,
    compute_shard_size,
    compute_tp_shards,
    filter_layers_for_rank,
    get_layer_pp_assignment,
    get_layers_for_stage,
    get_shard_for_rank,
    get_shard_spec,
    validate_shardable,
)


class ShardSpecTest(absltest.TestCase):
    """Tests for ShardSpec class."""

    def test_row_spec(self) -> None:
        """Test row-parallel spec creation."""
        spec = ShardSpec.row()
        self.assertEqual(spec.dim, ShardDim.ROW)
        self.assertTrue(spec.contiguous)

    def test_column_spec(self) -> None:
        """Test column-parallel spec creation."""
        spec = ShardSpec.column()
        self.assertEqual(spec.dim, ShardDim.COLUMN)

    def test_replicate_spec(self) -> None:
        """Test replicate spec creation."""
        spec = ShardSpec.replicate()
        self.assertEqual(spec.dim, ShardDim.REPLICATE)

    def test_to_dict(self) -> None:
        """Test serialization."""
        spec = ShardSpec.row(contiguous=False)
        d = spec.to_dict()
        self.assertEqual(d["dim"], "ROW")
        self.assertFalse(d["contiguous"])


class GetShardSpecTest(absltest.TestCase):
    """Tests for get_shard_spec function."""

    def test_llama_q_proj(self) -> None:
        """Test LLaMA Q projection is row-parallel."""
        spec = get_shard_spec("llama", "layers.0.self_attn.q_proj.weight")
        self.assertEqual(spec.dim, ShardDim.ROW)

    def test_llama_o_proj(self) -> None:
        """Test LLaMA O projection is column-parallel."""
        spec = get_shard_spec("llama", "layers.15.self_attn.o_proj.weight")
        self.assertEqual(spec.dim, ShardDim.COLUMN)

    def test_llama_layernorm(self) -> None:
        """Test LLaMA LayerNorm is replicated."""
        spec = get_shard_spec("llama", "layers.0.input_layernorm.weight")
        self.assertEqual(spec.dim, ShardDim.REPLICATE)

    def test_llama_mlp_gate(self) -> None:
        """Test LLaMA MLP gate is row-parallel."""
        spec = get_shard_spec("llama", "layers.0.mlp.gate_proj.weight")
        self.assertEqual(spec.dim, ShardDim.ROW)

    def test_llama_mlp_down(self) -> None:
        """Test LLaMA MLP down is column-parallel."""
        spec = get_shard_spec("llama", "layers.0.mlp.down_proj.weight")
        self.assertEqual(spec.dim, ShardDim.COLUMN)

    def test_gpt2_attn(self) -> None:
        """Test GPT-2 attention is row-parallel."""
        spec = get_shard_spec("gpt2", "h.0.attn.c_attn.weight")
        self.assertEqual(spec.dim, ShardDim.ROW)

    def test_mistral_same_as_llama(self) -> None:
        """Test Mistral uses same rules as LLaMA."""
        llama_spec = get_shard_spec("llama", "layers.0.self_attn.q_proj.weight")
        mistral_spec = get_shard_spec("mistral", "layers.0.self_attn.q_proj.weight")
        self.assertEqual(llama_spec.dim, mistral_spec.dim)

    def test_unknown_model_type(self) -> None:
        """Test error on unknown model type."""
        with self.assertRaises(ValueError):
            get_shard_spec("unknown_model", "layer.weight")

    def test_unmatched_layer_replicated(self) -> None:
        """Test unmatched layers default to replicated."""
        spec = get_shard_spec("llama", "random_layer.weight")
        self.assertEqual(spec.dim, ShardDim.REPLICATE)

    def test_model_shard_rules_exist(self) -> None:
        """Test expected model types have rules."""
        expected = ["llama", "mistral", "gpt2", "falcon", "phi"]
        for model in expected:
            self.assertIn(model, MODEL_SHARD_RULES)


class ComputeTPShardsTest(absltest.TestCase):
    """Tests for compute_tp_shards function."""

    def test_shard_dim_0(self) -> None:
        """Test sharding along dimension 0."""
        tensor = torch.randn(8, 4)
        shards = compute_tp_shards(tensor, dim=0, tp_degree=2)
        self.assertEqual(len(shards), 2)
        self.assertEqual(shards[0].shape, (4, 4))
        self.assertEqual(shards[1].shape, (4, 4))

    def test_shard_dim_1(self) -> None:
        """Test sharding along dimension 1."""
        tensor = torch.randn(4, 8)
        shards = compute_tp_shards(tensor, dim=1, tp_degree=4)
        self.assertEqual(len(shards), 4)
        for shard in shards:
            self.assertEqual(shard.shape, (4, 2))

    def test_shard_preserves_data(self) -> None:
        """Test sharding preserves tensor data."""
        tensor = torch.arange(12).reshape(3, 4)
        shards = compute_tp_shards(tensor, dim=1, tp_degree=2)
        reconstructed = torch.cat(shards, dim=1)
        self.assertTrue(torch.equal(tensor, reconstructed))

    def test_invalid_dim(self) -> None:
        """Test error on invalid dimension."""
        tensor = torch.randn(4, 4)
        with self.assertRaises(ValueError):
            compute_tp_shards(tensor, dim=2, tp_degree=2)

    def test_not_divisible(self) -> None:
        """Test error when not divisible."""
        tensor = torch.randn(5, 4)
        with self.assertRaises(ValueError):
            compute_tp_shards(tensor, dim=0, tp_degree=2)

    def test_3d_tensor(self) -> None:
        """Test sharding 3D tensor."""
        tensor = torch.randn(2, 8, 4)
        shards = compute_tp_shards(tensor, dim=1, tp_degree=2)
        self.assertEqual(len(shards), 2)
        self.assertEqual(shards[0].shape, (2, 4, 4))


class GetShardForRankTest(absltest.TestCase):
    """Tests for get_shard_for_rank function."""

    def test_row_shard(self) -> None:
        """Test getting row-parallel shard."""
        tensor = torch.arange(16).reshape(4, 4)
        spec = ShardSpec.row()
        shard = get_shard_for_rank(tensor, spec, tp_rank=1, tp_degree=2)
        self.assertEqual(shard.shape, (2, 4))
        self.assertTrue(torch.equal(shard, tensor[2:4, :]))

    def test_column_shard(self) -> None:
        """Test getting column-parallel shard."""
        tensor = torch.arange(16).reshape(4, 4)
        spec = ShardSpec.column()
        shard = get_shard_for_rank(tensor, spec, tp_rank=0, tp_degree=2)
        self.assertEqual(shard.shape, (4, 2))
        self.assertTrue(torch.equal(shard, tensor[:, 0:2]))

    def test_replicate(self) -> None:
        """Test replicated returns full tensor."""
        tensor = torch.randn(4, 4)
        spec = ShardSpec.replicate()
        shard = get_shard_for_rank(tensor, spec, tp_rank=1, tp_degree=4)
        self.assertTrue(torch.equal(shard, tensor))

    def test_contiguous(self) -> None:
        """Test contiguous flag."""
        tensor = torch.randn(4, 4)
        spec = ShardSpec.row(contiguous=True)
        shard = get_shard_for_rank(tensor, spec, tp_rank=0, tp_degree=2)
        self.assertTrue(shard.is_contiguous())


class ComputeShardSizeTest(absltest.TestCase):
    """Tests for compute_shard_size function."""

    def test_row_shard_size(self) -> None:
        """Test row shard size computation."""
        shape = (8, 4)
        spec = ShardSpec.row()
        shard_shape = compute_shard_size(shape, spec, tp_degree=2)
        self.assertEqual(shard_shape, (4, 4))

    def test_column_shard_size(self) -> None:
        """Test column shard size computation."""
        shape = (4, 16)
        spec = ShardSpec.column()
        shard_shape = compute_shard_size(shape, spec, tp_degree=4)
        self.assertEqual(shard_shape, (4, 4))

    def test_replicate_size(self) -> None:
        """Test replicated keeps original size."""
        shape = (4, 8)
        spec = ShardSpec.replicate()
        shard_shape = compute_shard_size(shape, spec, tp_degree=8)
        self.assertEqual(shard_shape, shape)


class ValidateShardableTest(absltest.TestCase):
    """Tests for validate_shardable function."""

    def test_valid_shard(self) -> None:
        """Test valid sharding returns no errors."""
        errors = validate_shardable((8, 4), ShardSpec.row(), tp_degree=2)
        self.assertEqual(errors, [])

    def test_invalid_dimension(self) -> None:
        """Test error on invalid dimension."""
        errors = validate_shardable((4,), ShardSpec.column(), tp_degree=2)
        self.assertGreater(len(errors), 0)
        self.assertIn("exceeds", errors[0])

    def test_not_divisible(self) -> None:
        """Test error when not divisible."""
        errors = validate_shardable((5, 4), ShardSpec.row(), tp_degree=2)
        self.assertGreater(len(errors), 0)
        self.assertIn("divisible", errors[0])

    def test_replicate_always_valid(self) -> None:
        """Test replicate spec is always valid."""
        errors = validate_shardable((3, 5, 7), ShardSpec.replicate(), tp_degree=4)
        self.assertEqual(errors, [])


class GetLayerPPAssignmentTest(absltest.TestCase):
    """Tests for get_layer_pp_assignment function."""

    def test_uniform_distribution(self) -> None:
        """Test layers are uniformly distributed."""
        # 32 layers, 4 PP stages -> 8 layers each
        self.assertEqual(get_layer_pp_assignment("layers.0.weight", 32, 4), 0)
        self.assertEqual(get_layer_pp_assignment("layers.7.weight", 32, 4), 0)
        self.assertEqual(get_layer_pp_assignment("layers.8.weight", 32, 4), 1)
        self.assertEqual(get_layer_pp_assignment("layers.31.weight", 32, 4), 3)

    def test_embeddings_first_stage(self) -> None:
        """Test embeddings go to first stage."""
        self.assertEqual(get_layer_pp_assignment("embed_tokens.weight", 32, 4), 0)

    def test_lm_head_last_stage(self) -> None:
        """Test LM head goes to last stage."""
        self.assertEqual(get_layer_pp_assignment("lm_head.weight", 32, 4), 3)

    def test_final_norm_last_stage(self) -> None:
        """Test final norm goes to last stage."""
        self.assertEqual(get_layer_pp_assignment("model.norm.weight", 32, 4), 3)


class GetLayersForStageTest(absltest.TestCase):
    """Tests for get_layers_for_stage function."""

    def test_uniform_distribution(self) -> None:
        """Test uniform layer distribution."""
        # 32 layers, 4 stages
        start, end = get_layers_for_stage(32, 4, 0)
        self.assertEqual((start, end), (0, 8))

        start, end = get_layers_for_stage(32, 4, 1)
        self.assertEqual((start, end), (8, 16))

        start, end = get_layers_for_stage(32, 4, 3)
        self.assertEqual((start, end), (24, 32))

    def test_with_remainder(self) -> None:
        """Test distribution with uneven layers."""
        # 10 layers, 3 stages -> 4, 3, 3
        start, end = get_layers_for_stage(10, 3, 0)
        self.assertEqual((start, end), (0, 4))

        start, end = get_layers_for_stage(10, 3, 1)
        self.assertEqual((start, end), (4, 7))

        start, end = get_layers_for_stage(10, 3, 2)
        self.assertEqual((start, end), (7, 10))


class FilterLayersForRankTest(absltest.TestCase):
    """Tests for filter_layers_for_rank function."""

    def test_filter_by_pp_rank(self) -> None:
        """Test filtering layers by PP rank."""
        layers = [
            "layers.0.weight",
            "layers.1.weight",
            "layers.2.weight",
            "layers.3.weight",
        ]
        filtered = filter_layers_for_rank(layers, num_layers=4, pp_degree=2, pp_rank=0)
        self.assertEqual(filtered, ["layers.0.weight", "layers.1.weight"])

        filtered = filter_layers_for_rank(layers, num_layers=4, pp_degree=2, pp_rank=1)
        self.assertEqual(filtered, ["layers.2.weight", "layers.3.weight"])

    def test_includes_embeddings(self) -> None:
        """Test embeddings included for first rank."""
        layers = ["embed_tokens.weight", "layers.0.weight"]
        filtered = filter_layers_for_rank(layers, num_layers=2, pp_degree=2, pp_rank=0)
        self.assertIn("embed_tokens.weight", filtered)

    def test_excludes_embeddings_other_ranks(self) -> None:
        """Test embeddings excluded for non-first ranks."""
        layers = ["embed_tokens.weight", "layers.0.weight"]
        filtered = filter_layers_for_rank(layers, num_layers=2, pp_degree=2, pp_rank=1)
        self.assertNotIn("embed_tokens.weight", filtered)

    def test_includes_lm_head(self) -> None:
        """Test LM head included for last rank."""
        layers = ["layers.1.weight", "lm_head.weight"]
        filtered = filter_layers_for_rank(layers, num_layers=2, pp_degree=2, pp_rank=1)
        self.assertIn("lm_head.weight", filtered)


if __name__ == "__main__":
    absltest.main()

