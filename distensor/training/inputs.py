"""Input validation and splitting helpers for training."""

from __future__ import annotations

from typing import Any

import torch

from distensor.core.config import InputKeyMode, InputShardingPolicy
from distensor.core.exceptions import ConfigurationError, TrainingError


def split_batch_across_dp(
    batch: torch.Tensor,
    labels: torch.Tensor,
    dp_degree: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Split a tensor batch and labels across DP replicas.

    Example:
        >>> import torch
        >>> from distensor.training.inputs import split_batch_across_dp
        >>> batch = torch.zeros(4, 2)
        >>> labels = torch.zeros(4, dtype=torch.long)
        >>> splits = split_batch_across_dp(batch, labels, dp_degree=2)
        >>> sorted(splits.keys())
        [0, 1]
    """
    if dp_degree <= 0:
        raise ConfigurationError("dp_degree must be positive", {"dp_degree": dp_degree})
    if batch.size(0) != labels.size(0):
        raise ConfigurationError(
            "Batch and labels must have same leading dimension",
            {"batch_size": int(batch.size(0)), "labels_size": int(labels.size(0))},
        )
    batch_size = int(batch.size(0))
    if dp_degree == 1:
        return {0: (batch, labels)}
    if batch_size < dp_degree:
        raise ConfigurationError(
            "Global batch size must be >= dp_degree for DP training",
            {"batch_size": batch_size, "dp_degree": dp_degree},
        )

    base = batch_size // dp_degree
    remainder = batch_size % dp_degree
    splits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    start = 0
    for dp_rank in range(dp_degree):
        size = base + (1 if dp_rank < remainder else 0)
        end = start + size
        splits[dp_rank] = (batch[start:end], labels[start:end])
        start = end
    return splits


def _validate_dict_batch(
    batch: dict[str, Any],
    policy: InputShardingPolicy,
    ignore_missing: set[str] | None = None,
) -> None:
    """Validate a dict batch against input sharding policy."""
    ignore = ignore_missing or set()
    missing = policy.required_keys() - set(batch.keys()) - ignore
    if missing:
        raise TrainingError(
            f"Dict batch missing required keys: {sorted(missing)}",
            {"missing": sorted(missing), "provided": sorted(batch.keys())},
        )

    if not policy.allow_extra_keys:
        unknown = set(batch.keys()) - set(policy.rules.keys())
        if unknown:
            raise TrainingError(
                f"Dict batch has unknown keys (allow_extra_keys=False): {sorted(unknown)}",
                {"unknown": sorted(unknown), "allowed": sorted(policy.rules.keys())},
            )

    shard_sizes: dict[int, list[tuple[str, int]]] = {}
    for key, value in batch.items():
        rule = policy.get_rule(key)
        if rule is None:
            continue
        if rule.mode == InputKeyMode.SHARD:
            if not isinstance(value, torch.Tensor):
                raise TrainingError(
                    f"Sharded key {key!r} must be a torch.Tensor, got {type(value).__name__}",
                    {"key": key, "type": type(value).__name__},
                )
            if value.dim() <= rule.shard_dim:
                raise TrainingError(
                    f"Sharded key {key!r} has {value.dim()} dims, but shard_dim={rule.shard_dim}",
                    {"key": key, "dims": value.dim(), "shard_dim": rule.shard_dim},
                )
            size = int(value.size(rule.shard_dim))
            shard_sizes.setdefault(rule.shard_dim, []).append((key, size))

    for shard_dim, entries in shard_sizes.items():
        sizes = {s for _, s in entries}
        if len(sizes) > 1:
            raise TrainingError(
                f"Sharded keys on dim {shard_dim} have inconsistent sizes",
                {"dim": shard_dim, "key_sizes": dict(entries)},
            )


def split_dict_batch_across_dp(
    batch: dict[str, Any],
    policy: InputShardingPolicy,
    dp_degree: int,
) -> dict[int, dict[str, Any]]:
    """Split a dict batch across DP replicas using input sharding policy.

    Example:
        >>> import torch
        >>> from distensor.core.config import InputShardingPolicy, SHARD_DIM0
        >>> from distensor.training.inputs import split_dict_batch_across_dp
        >>> policy = InputShardingPolicy(rules={"input_ids": SHARD_DIM0})
        >>> batch = {"input_ids": torch.zeros(4, 2)}
        >>> splits = split_dict_batch_across_dp(batch, policy, dp_degree=2)
        >>> sorted(splits.keys())
        [0, 1]
    """
    if dp_degree <= 0:
        raise ConfigurationError("dp_degree must be positive", {"dp_degree": dp_degree})
    if dp_degree == 1:
        return {0: batch}

    _validate_dict_batch(batch, policy)

    batch_size: int | None = None
    for key, value in batch.items():
        rule = policy.get_rule(key)
        if rule is not None and rule.mode == InputKeyMode.SHARD and isinstance(value, torch.Tensor):
            batch_size = int(value.size(rule.shard_dim))
            break

    if batch_size is None:
        raise ConfigurationError(
            "No sharded tensor found in dict batch to determine batch size",
            {"keys": sorted(batch.keys())},
        )

    if batch_size < dp_degree:
        raise ConfigurationError(
            "Global batch size must be >= dp_degree for DP training",
            {"batch_size": batch_size, "dp_degree": dp_degree},
        )

    base = batch_size // dp_degree
    remainder = batch_size % dp_degree
    boundaries: list[tuple[int, int]] = []
    start = 0
    for dp_rank in range(dp_degree):
        size = base + (1 if dp_rank < remainder else 0)
        boundaries.append((start, start + size))
        start += size

    splits: dict[int, dict[str, Any]] = {dp_rank: {} for dp_rank in range(dp_degree)}
    for key, value in batch.items():
        rule = policy.get_rule(key) or policy.default_rule

        if rule.mode == InputKeyMode.SHARD and isinstance(value, torch.Tensor):
            for dp_rank, (lo, hi) in enumerate(boundaries):
                if rule.shard_dim == 0:
                    splits[dp_rank][key] = value[lo:hi]
                else:
                    splits[dp_rank][key] = value.narrow(rule.shard_dim, lo, hi - lo)
        else:
            for dp_rank in range(dp_degree):
                splits[dp_rank][key] = value

    return splits


__all__ = [
    "_validate_dict_batch",
    "split_batch_across_dp",
    "split_dict_batch_across_dp",
]
