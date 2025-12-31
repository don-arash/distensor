import torch
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.nn.sharding.apply import (
    apply_tp_spec_to_state_dict,
    shard_linear_module,
    shard_tensor_for_tp_rank,
)
from distensor.nn.sharding.tensor_spec import Replicate, Shard, TensorParallelSpec


class ShardTensorTest(absltest.TestCase):
    def test_shard_dim0(self) -> None:
        t = torch.arange(8).view(4, 2)
        shard = shard_tensor_for_tp_rank(t, shard_dim=0, tp_rank=1, tp_degree=2)
        self.assertTrue(torch.equal(shard, t[2:4]))

    def test_shard_dim1(self) -> None:
        t = torch.arange(8).view(2, 4)
        shard = shard_tensor_for_tp_rank(t, shard_dim=1, tp_rank=1, tp_degree=2)
        self.assertTrue(torch.equal(shard, t[:, 2:4]))

    def test_invalid_divisibility_raises(self) -> None:
        t = torch.arange(6).view(3, 2)
        with self.assertRaises(ConfigurationError):
            shard_tensor_for_tp_rank(t, shard_dim=0, tp_rank=0, tp_degree=4)


class ShardLinearTest(absltest.TestCase):
    def test_column_parallel(self) -> None:
        lin = torch.nn.Linear(6, 4, bias=True)
        torch.nn.init.eye_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
        sharded = shard_linear_module(lin, shard_dim=0, tp_rank=1, tp_degree=2, param_name="w")
        self.assertEqual(sharded.out_features, 2)
        self.assertTrue(torch.equal(sharded.weight, lin.weight[2:4]))

    def test_row_parallel_no_bias(self) -> None:
        lin = torch.nn.Linear(6, 4, bias=False)
        torch.nn.init.eye_(lin.weight)
        sharded = shard_linear_module(lin, shard_dim=1, tp_rank=1, tp_degree=3, param_name="w")
        self.assertEqual(sharded.in_features, 2)
        self.assertEqual(sharded.out_features, 4)
        self.assertTrue(torch.equal(sharded.weight, lin.weight[:, 2:4]))

    def test_row_parallel_bias_raises(self) -> None:
        lin = torch.nn.Linear(6, 4, bias=True)
        with self.assertRaises(ConfigurationError):
            shard_linear_module(lin, shard_dim=1, tp_rank=0, tp_degree=2, param_name="w")


class ApplySpecTest(absltest.TestCase):
    def test_apply_spec(self) -> None:
        spec = TensorParallelSpec(
            specs={
                "a": Shard(dim=0),
                "b": Replicate(),
            }
        )
        state = {
            "a": torch.arange(8).view(4, 2),
            "b": torch.ones(3),
        }
        sharded = apply_tp_spec_to_state_dict(state, spec, tp_rank=1, tp_degree=2)
        self.assertEqual(sharded["a"].shape, (2, 2))
        self.assertTrue(torch.equal(sharded["b"], torch.ones(3)))


if __name__ == "__main__":
    absltest.main()
