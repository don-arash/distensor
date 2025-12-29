"""Tests for DP semantics in Trainer."""

from __future__ import annotations

import torch
from absl.testing import absltest

from distensor.core.exceptions import ConfigurationError
from distensor.training.trainer import _split_batch_across_dp


class DPSplittingTest(absltest.TestCase):
    def test_split_batch_across_dp_disjoint_and_complete(self) -> None:
        batch = torch.arange(10).view(10, 1)
        labels = torch.arange(10).view(10, 1) + 100
        splits = _split_batch_across_dp(batch, labels, dp_degree=3)

        self.assertEqual(set(splits.keys()), {0, 1, 2})
        seen = []
        seen_labels = []
        for _, (b, y) in splits.items():
            self.assertEqual(b.size(0), y.size(0))
            seen.append(b[:, 0])
            seen_labels.append(y[:, 0])

        seen_cat = torch.cat(seen, dim=0)
        labels_cat = torch.cat(seen_labels, dim=0)

        self.assertTrue(torch.equal(seen_cat, torch.arange(10)))
        self.assertTrue(torch.equal(labels_cat, torch.arange(10) + 100))

    def test_split_batch_requires_batch_ge_dp(self) -> None:
        batch = torch.zeros(1, 4)
        labels = torch.zeros(1, 4)
        with self.assertRaises(ConfigurationError):
            _split_batch_across_dp(batch, labels, dp_degree=2)


if __name__ == "__main__":
    absltest.main()


