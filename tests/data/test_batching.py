"""Tests for batch collation and splitting."""

import torch
from absl.testing import absltest

from distensor.core.exceptions import DataError
from distensor.data.batching import (
    BatchSplitter,
    collate_samples,
    get_batch_size,
    merge_batches,
)


class CollateSamplesTest(absltest.TestCase):
    """Tests for collate_samples function."""

    def test_collate_simple(self) -> None:
        """Test basic collation."""
        samples = [
            {"x": torch.tensor([1, 2, 3])},
            {"x": torch.tensor([4, 5, 6])},
            {"x": torch.tensor([7, 8, 9])},
        ]

        batch = collate_samples(samples)

        self.assertIn("x", batch)
        self.assertEqual(batch["x"].shape, (3, 3))
        torch.testing.assert_close(
            batch["x"],
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        )

    def test_collate_multiple_fields(self) -> None:
        """Test collation with multiple fields."""
        samples = [
            {"input_ids": torch.tensor([1, 2]), "labels": torch.tensor([0])},
            {"input_ids": torch.tensor([3, 4]), "labels": torch.tensor([1])},
        ]

        batch = collate_samples(samples)

        self.assertIn("input_ids", batch)
        self.assertIn("labels", batch)
        self.assertEqual(batch["input_ids"].shape, (2, 2))
        self.assertEqual(batch["labels"].shape, (2, 1))

    def test_collate_with_padding(self) -> None:
        """Test collation with variable-length sequences."""
        samples = [
            {"x": torch.tensor([1, 2, 3])},
            {"x": torch.tensor([4, 5])},
            {"x": torch.tensor([6])},
        ]

        batch = collate_samples(samples, pad_value=0)

        self.assertEqual(batch["x"].shape, (3, 3))
        torch.testing.assert_close(
            batch["x"],
            torch.tensor([[1, 2, 3], [4, 5, 0], [6, 0, 0]]),
        )

    def test_collate_empty_raises(self) -> None:
        """Test that empty sample list raises error."""
        with self.assertRaises(DataError) as cm:
            collate_samples([])
        self.assertIn("empty", str(cm.exception).lower())

    def test_collate_inconsistent_keys_raises(self) -> None:
        """Test that inconsistent keys raise error."""
        samples = [
            {"x": torch.tensor([1])},
            {"y": torch.tensor([2])},
        ]

        with self.assertRaises(DataError):
            collate_samples(samples)


class BatchSplitterDPTest(absltest.TestCase):
    """Tests for DP splitting."""

    def setUp(self) -> None:
        self.splitter = BatchSplitter()

    def test_split_for_dp(self) -> None:
        """Test splitting batch for DP replicas."""
        batch = {
            "x": torch.arange(16).reshape(16, 1),
        }

        splits = self.splitter.split_for_dp(batch, dp_degree=4)

        self.assertEqual(len(splits), 4)
        for i, split in enumerate(splits):
            self.assertEqual(split["x"].shape, (4, 1))
            expected = torch.arange(i * 4, (i + 1) * 4).reshape(4, 1)
            torch.testing.assert_close(split["x"], expected)

    def test_split_dp_degree_1(self) -> None:
        """Test that dp_degree=1 returns original batch."""
        batch = {"x": torch.randn(8, 10)}

        splits = self.splitter.split_for_dp(batch, dp_degree=1)

        self.assertEqual(len(splits), 1)
        torch.testing.assert_close(splits[0]["x"], batch["x"])

    def test_split_indivisible_raises(self) -> None:
        """Test that indivisible batch size raises error."""
        batch = {"x": torch.randn(10, 5)}  # 10 not divisible by 4

        with self.assertRaises(DataError) as cm:
            self.splitter.split_for_dp(batch, dp_degree=4)
        self.assertIn("not divisible", str(cm.exception))

    def test_split_invalid_dp_degree_raises(self) -> None:
        """Test that invalid dp_degree raises error."""
        batch = {"x": torch.randn(8, 5)}

        with self.assertRaises(DataError):
            self.splitter.split_for_dp(batch, dp_degree=0)

        with self.assertRaises(DataError):
            self.splitter.split_for_dp(batch, dp_degree=-1)


class BatchSplitterMicrobatchTest(absltest.TestCase):
    """Tests for micro-batch splitting."""

    def setUp(self) -> None:
        self.splitter = BatchSplitter()

    def test_split_into_microbatches(self) -> None:
        """Test splitting into micro-batches."""
        batch = {
            "x": torch.arange(32).reshape(32, 1),
        }

        micros = self.splitter.split_into_microbatches(batch, micro_batch_size=8)

        self.assertEqual(len(micros), 4)
        for i, micro in enumerate(micros):
            self.assertEqual(micro["x"].shape, (8, 1))
            expected = torch.arange(i * 8, (i + 1) * 8).reshape(8, 1)
            torch.testing.assert_close(micro["x"], expected)

    def test_split_microbatch_equal_batch(self) -> None:
        """Test when micro_batch_size equals batch size."""
        batch = {"x": torch.randn(16, 10)}

        micros = self.splitter.split_into_microbatches(batch, micro_batch_size=16)

        self.assertEqual(len(micros), 1)
        torch.testing.assert_close(micros[0]["x"], batch["x"])

    def test_split_microbatch_indivisible_raises(self) -> None:
        """Test that indivisible size raises error."""
        batch = {"x": torch.randn(10, 5)}

        with self.assertRaises(DataError) as cm:
            self.splitter.split_into_microbatches(batch, micro_batch_size=3)
        self.assertIn("not divisible", str(cm.exception))


class BatchSplitterMultipleFieldsTest(absltest.TestCase):
    """Tests for splitting with multiple fields."""

    def setUp(self) -> None:
        self.splitter = BatchSplitter()

    def test_split_preserves_fields(self) -> None:
        """Test that all fields are split correctly."""
        batch = {
            "input_ids": torch.randint(0, 100, (16, 32)),
            "attention_mask": torch.ones(16, 32),
            "labels": torch.randint(0, 10, (16,)),
        }

        splits = self.splitter.split_for_dp(batch, dp_degree=4)

        for split in splits:
            self.assertEqual(split["input_ids"].shape, (4, 32))
            self.assertEqual(split["attention_mask"].shape, (4, 32))
            self.assertEqual(split["labels"].shape, (4,))


class GetBatchSizeTest(absltest.TestCase):
    """Tests for get_batch_size function."""

    def test_get_batch_size(self) -> None:
        """Test getting batch size."""
        batch = {"x": torch.randn(32, 10)}
        self.assertEqual(get_batch_size(batch), 32)

    def test_get_batch_size_scalar(self) -> None:
        """Test batch size for scalar tensor."""
        batch = {"x": torch.tensor(1.0)}
        self.assertEqual(get_batch_size(batch), 1)

    def test_get_batch_size_empty_raises(self) -> None:
        """Test that empty batch raises error."""
        with self.assertRaises(DataError):
            get_batch_size({})


class MergeBatchesTest(absltest.TestCase):
    """Tests for merge_batches function."""

    def test_merge_batches(self) -> None:
        """Test merging multiple batches."""
        batches = [
            {"x": torch.tensor([[1, 2], [3, 4]])},
            {"x": torch.tensor([[5, 6], [7, 8]])},
        ]

        merged = merge_batches(batches)

        self.assertEqual(merged["x"].shape, (4, 2))
        torch.testing.assert_close(
            merged["x"],
            torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]]),
        )

    def test_merge_single_batch(self) -> None:
        """Test merging single batch returns it unchanged."""
        batch = {"x": torch.randn(4, 10)}

        merged = merge_batches([batch])

        torch.testing.assert_close(merged["x"], batch["x"])

    def test_merge_empty_raises(self) -> None:
        """Test merging empty list raises error."""
        with self.assertRaises(DataError):
            merge_batches([])

    def test_merge_inconsistent_keys_raises(self) -> None:
        """Test merging batches with different keys raises error."""
        batches = [
            {"x": torch.randn(2, 3)},
            {"y": torch.randn(2, 3)},
        ]

        with self.assertRaises(DataError):
            merge_batches(batches)


if __name__ == "__main__":
    absltest.main()
