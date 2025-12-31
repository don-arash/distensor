import torch
from absl.testing import absltest

from distensor.core.config import InputKeyMode, InputKeyRule, InputShardingPolicy
from distensor.core.exceptions import ConfigurationError, TrainingError
from distensor.training.inputs import (
    _validate_dict_batch,
    split_batch_across_dp,
    split_dict_batch_across_dp,
)


def make_policy() -> InputShardingPolicy:
    return InputShardingPolicy(
        rules={
            "input_ids": InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=True),
            "attention_mask": InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=False),
            "labels": InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=False),
        },
        allow_extra_keys=False,
    )


class ValidateDictBatchTest(absltest.TestCase):
    def test_missing_required(self) -> None:
        policy = make_policy()
        with self.assertRaises(TrainingError):
            _validate_dict_batch({"attention_mask": torch.ones(2, 2)}, policy)

    def test_unknown_key(self) -> None:
        policy = make_policy()
        with self.assertRaises(TrainingError):
            _validate_dict_batch({"input_ids": torch.ones(2, 2), "foo": torch.ones(2, 2)}, policy)

    def test_inconsistent_sizes(self) -> None:
        policy = make_policy()
        with self.assertRaises(TrainingError):
            _validate_dict_batch(
                {
                    "input_ids": torch.ones(4, 2),
                    "attention_mask": torch.ones(5, 2),
                },
                policy,
            )

    def test_valid(self) -> None:
        policy = make_policy()
        _validate_dict_batch(
            {
                "input_ids": torch.ones(4, 2),
                "attention_mask": torch.ones(4, 2),
            },
            policy,
        )


class SplitTensorBatchTest(absltest.TestCase):
    def test_split_even(self) -> None:
        x = torch.arange(8).view(4, 2)
        y = torch.arange(4)
        splits = split_batch_across_dp(x, y, dp_degree=2)
        self.assertEqual(splits[0][0].shape, (2, 2))
        self.assertEqual(splits[1][0].shape, (2, 2))

    def test_split_uneven(self) -> None:
        x = torch.arange(10).view(5, 2)
        y = torch.arange(5)
        splits = split_batch_across_dp(x, y, dp_degree=3)
        self.assertEqual(splits[0][0].shape[0], 2)
        self.assertEqual(splits[1][0].shape[0], 2)
        self.assertEqual(splits[2][0].shape[0], 1)

    def test_invalid_small_batch(self) -> None:
        x = torch.arange(2).view(2, 1)
        y = torch.arange(2)
        with self.assertRaises(ConfigurationError):
            split_batch_across_dp(x, y, dp_degree=3)


class SplitDictBatchTest(absltest.TestCase):
    def test_split_dict(self) -> None:
        policy = InputShardingPolicy(
            rules={
                "input_ids": InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=0, required=True),
                "attention_mask": InputKeyRule(
                    mode=InputKeyMode.SHARD, shard_dim=0, required=False
                ),
            },
            allow_extra_keys=True,
            default_rule=InputKeyRule(mode=InputKeyMode.REPLICATE, required=False),
        )
        batch = {
            "input_ids": torch.arange(8).view(4, 2),
            "attention_mask": torch.ones(4, 2),
            "task": "cls",
        }
        splits = split_dict_batch_across_dp(batch, policy, dp_degree=2)
        self.assertEqual(splits[0]["input_ids"].shape, (2, 2))
        self.assertEqual(splits[1]["input_ids"].shape, (2, 2))
        self.assertEqual(splits[0]["task"], "cls")
        self.assertEqual(splits[1]["task"], "cls")

    def test_shard_dim1(self) -> None:
        policy = InputShardingPolicy(
            rules={"x": InputKeyRule(mode=InputKeyMode.SHARD, shard_dim=1, required=True)},
            allow_extra_keys=False,
        )
        batch = {"x": torch.arange(12).view(3, 4)}
        splits = split_dict_batch_across_dp(batch, policy, dp_degree=2)
        self.assertEqual(splits[0]["x"].shape, (3, 2))
        self.assertEqual(splits[1]["x"].shape, (3, 2))


if __name__ == "__main__":
    absltest.main()
