"""Batch collation and splitting utilities.

This module provides functions for collating samples into batches and
splitting batches for data-parallel and micro-batch processing.

Example:
    Collate samples and split for DP:

    >>> from distensor.data import collate_samples, BatchSplitter
    >>> samples = [{"input_ids": torch.tensor([1, 2, 3])}, ...]
    >>> batch = collate_samples(samples)
    >>> splitter = BatchSplitter()
    >>> dp_batches = splitter.split_for_dp(batch, dp_degree=4)
"""

import torch

from distensor.core.exceptions import DataError


def collate_samples(
    samples: list[dict[str, torch.Tensor]],
    pad_value: int = 0,
) -> dict[str, torch.Tensor]:
    """Collate a list of samples into a batch.

    Stacks tensors from each sample into batch tensors. Handles variable-length
    sequences by padding to the maximum length in the batch.

    Args:
        samples: List of sample dicts, each mapping field names to tensors.
        pad_value: Value to use for padding variable-length sequences.

    Returns:
        Batch dict mapping field names to stacked tensors.

    Raises:
        DataError: If samples have inconsistent keys or incompatible shapes.

    Example:
        >>> samples = [
        ...     {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([0])},
        ...     {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([1])},
        ... ]
        >>> batch = collate_samples(samples, pad_value=0)
        >>> batch["input_ids"]
        tensor([[1, 2, 3],
                [4, 5, 0]])
    """
    if not samples:
        raise DataError("Cannot collate empty sample list", {"samples": 0})

    keys = set(samples[0].keys())
    for i, sample in enumerate(samples[1:], start=1):
        if set(sample.keys()) != keys:
            raise DataError(
                f"Sample {i} has different keys than sample 0",
                {
                    "sample_0_keys": sorted(keys),
                    "sample_i_keys": sorted(sample.keys()),
                    "sample_index": i,
                },
            )

    batch = {}
    for key in keys:
        tensors = [sample[key] for sample in samples]
        batch[key] = _stack_tensors(tensors, pad_value)

    return batch


def _stack_tensors(
    tensors: list[torch.Tensor],
    pad_value: int = 0,
) -> torch.Tensor:
    """Stack tensors, padding if necessary for variable lengths.

    Args:
        tensors: List of tensors to stack.
        pad_value: Value for padding.

    Returns:
        Stacked tensor with shape [batch_size, ...].
    """
    # Check if all tensors have the same shape
    shapes = [t.shape for t in tensors]
    if all(s == shapes[0] for s in shapes):
        return torch.stack(tensors)

    # Need padding - find max shape in each dimension
    ndim = tensors[0].dim()
    if not all(t.dim() == ndim for t in tensors):
        # Different dimensions - just stack (will fail if truly incompatible)
        return torch.stack(tensors)

    max_shape = list(shapes[0])
    for shape in shapes[1:]:
        for i, dim_size in enumerate(shape):
            max_shape[i] = max(max_shape[i], dim_size)

    # Pad and stack
    padded = []
    for tensor in tensors:
        if tensor.shape == tuple(max_shape):
            padded.append(tensor)
        else:
            pad_tensor = torch.full(
                max_shape,
                pad_value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            slices = tuple(slice(0, s) for s in tensor.shape)
            pad_tensor[slices] = tensor
            padded.append(pad_tensor)

    return torch.stack(padded)


class BatchSplitter:
    """Utility for splitting batches for distributed training.

    Handles two types of splits:
    1. Data-parallel splits: divide batch across DP replicas
    2. Micro-batch splits: divide into smaller chunks for gradient accumulation/pipelining

    Example:
        >>> splitter = BatchSplitter()
        >>> # Split batch of 64 samples across 4 DP replicas
        >>> dp_batches = splitter.split_for_dp(batch, dp_degree=4)  # 4 batches of 16
        >>> # Split each DP batch into micro-batches of 4
        >>> micros = splitter.split_into_microbatches(dp_batches[0], micro_batch_size=4)
    """

    def split_for_dp(
        self,
        batch: dict[str, torch.Tensor],
        dp_degree: int,
    ) -> list[dict[str, torch.Tensor]]:
        """Split batch into shards for data-parallel replicas.

        Args:
            batch: Batch dict with tensors of shape [batch_size, ...].
            dp_degree: Number of data-parallel replicas.

        Returns:
            List of dp_degree batch dicts, each with batch_size/dp_degree samples.

        Raises:
            DataError: If batch size not divisible by dp_degree.
        """
        if dp_degree <= 0:
            raise DataError(
                f"dp_degree must be positive, got {dp_degree}",
                {"dp_degree": dp_degree},
            )

        if dp_degree == 1:
            return [batch]

        batch_size = self._get_batch_size(batch)
        if batch_size % dp_degree != 0:
            raise DataError(
                f"Batch size {batch_size} not divisible by dp_degree {dp_degree}",
                {"batch_size": batch_size, "dp_degree": dp_degree},
            )

        shard_size = batch_size // dp_degree
        return self._split_batch(batch, shard_size, dp_degree)

    def split_into_microbatches(
        self,
        batch: dict[str, torch.Tensor],
        micro_batch_size: int,
    ) -> list[dict[str, torch.Tensor]]:
        """Split batch into micro-batches.

        Args:
            batch: Batch dict with tensors of shape [batch_size, ...].
            micro_batch_size: Size of each micro-batch.

        Returns:
            List of micro-batch dicts.

        Raises:
            DataError: If batch size not divisible by micro_batch_size.
        """
        if micro_batch_size <= 0:
            raise DataError(
                f"micro_batch_size must be positive, got {micro_batch_size}",
                {"micro_batch_size": micro_batch_size},
            )

        batch_size = self._get_batch_size(batch)
        if batch_size % micro_batch_size != 0:
            raise DataError(
                f"Batch size {batch_size} not divisible by micro_batch_size {micro_batch_size}",
                {"batch_size": batch_size, "micro_batch_size": micro_batch_size},
            )

        num_microbatches = batch_size // micro_batch_size
        if num_microbatches == 1:
            return [batch]

        return self._split_batch(batch, micro_batch_size, num_microbatches)

    def _get_batch_size(self, batch: dict[str, torch.Tensor]) -> int:
        """Get batch size from first tensor."""
        if not batch:
            raise DataError("Cannot get batch size from empty batch", {})

        first_tensor = next(iter(batch.values()))
        if first_tensor.dim() == 0:
            return 1
        return first_tensor.shape[0]

    def _split_batch(
        self,
        batch: dict[str, torch.Tensor],
        chunk_size: int,
        num_chunks: int,
    ) -> list[dict[str, torch.Tensor]]:
        """Split batch into chunks."""
        splits = []
        for i in range(num_chunks):
            start = i * chunk_size
            end = start + chunk_size
            split_batch = {}
            for key, tensor in batch.items():
                if tensor.dim() == 0:
                    split_batch[key] = tensor
                else:
                    split_batch[key] = tensor[start:end]
            splits.append(split_batch)
        return splits


def get_batch_size(batch: dict[str, torch.Tensor]) -> int:
    """Get the batch size from a batch dict.

    Args:
        batch: Batch dict with tensors.

    Returns:
        Batch size (first dimension of first tensor).

    Raises:
        DataError: If batch is empty.
    """
    if not batch:
        raise DataError("Cannot get batch size from empty batch", {})

    first_tensor = next(iter(batch.values()))
    if first_tensor.dim() == 0:
        return 1
    return first_tensor.shape[0]


def merge_batches(batches: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Merge multiple batches into a single batch.

    Args:
        batches: List of batch dicts to merge.

    Returns:
        Merged batch dict with concatenated tensors.

    Raises:
        DataError: If batches have inconsistent keys.
    """
    if not batches:
        raise DataError("Cannot merge empty batch list", {})

    if len(batches) == 1:
        return batches[0]

    keys = set(batches[0].keys())
    for i, batch in enumerate(batches[1:], start=1):
        if set(batch.keys()) != keys:
            raise DataError(
                f"Batch {i} has different keys than batch 0",
                {
                    "batch_0_keys": sorted(keys),
                    "batch_i_keys": sorted(batch.keys()),
                    "batch_index": i,
                },
            )

    merged = {}
    for key in keys:
        tensors = [batch[key] for batch in batches]
        # Check if any tensor is scalar
        if tensors[0].dim() == 0:
            # For scalars, just take the first one (assume they're the same)
            merged[key] = tensors[0]
        else:
            merged[key] = torch.cat(tensors, dim=0)

    return merged
