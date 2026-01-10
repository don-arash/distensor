"""Ring AllGather over P2P transfers.

This module provides a production-ready ring AllGather implementation
that runs over the existing P2P transfer protocol. AllGather is the
second phase of ring AllReduce: each rank starts with a shard and
ends with the full concatenated tensor.

Used by ZeRO-3 to materialize full parameters before forward/backward.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import torch

SendChunkFn = Callable[[int, str, bytes, int], None]
RecvChunkFn = Callable[[str, float], bytes | None]


def ring_allgather(
    shard: torch.Tensor,
    *,
    group_size: int,
    my_rank: int,
    send_chunk: SendChunkFn,
    recv_chunk: RecvChunkFn,
    sync_id: str,
    timeout_seconds: float = 30.0,
) -> torch.Tensor:
    """AllGather shards across ranks using a ring algorithm.

    Each rank starts with a local shard and ends with the full concatenated
    tensor (all shards from all ranks, in rank order).

    Args:
        shard: Local tensor shard. Must be a dense CPU/GPU tensor.
        group_size: Total number of ranks in the group.
        my_rank: Local rank in the group, in [0, group_size).
        send_chunk: Callback to send bytes to a target rank. Signature:
            (target_rank, chunk_sync_id, payload_bytes, micro_batch_id) -> None.
        recv_chunk: Callback to receive bytes for a given chunk_sync_id. Signature:
            (chunk_sync_id, timeout_seconds) -> bytes | None.
        sync_id: Base sync id to namespace this all-gather.
        timeout_seconds: Timeout per expected chunk receive.

    Returns:
        Full concatenated tensor with all shards (flattened).

    Raises:
        ValueError: If arguments are invalid.
        TimeoutError: If a required chunk does not arrive in time.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if not (0 <= my_rank < group_size):
        raise ValueError(f"my_rank must be in [0, {group_size}), got {my_rank}")
    if group_size == 1:
        return shard.flatten()

    # Work on a flat view.
    flat_shard = shard.flatten()
    chunk_size = flat_shard.numel()

    # Initialize chunks list with None, placing my shard at my_rank.
    chunks: list[torch.Tensor | None] = [None] * group_size
    chunks[my_rank] = flat_shard.clone()

    send_to = (my_rank + 1) % group_size
    recv_from = (my_rank - 1 + group_size) % group_size

    # All-gather phase: O(n-1) steps
    for step in range(group_size - 1):
        # Send the chunk I received in the previous step (or my own on step 0).
        send_idx = (my_rank - step + group_size) % group_size
        recv_idx = (my_rank - step - 1 + group_size) % group_size

        out_sync = f"{sync_id}_ag_{step}_{my_rank}_to_{send_to}"
        in_sync = f"{sync_id}_ag_{step}_{recv_from}_to_{my_rank}"

        chunk_to_send = chunks[send_idx]
        if chunk_to_send is None:
            raise RuntimeError(f"AllGather bug: chunk {send_idx} is None at step {step}")

        send_chunk(send_to, out_sync, _serialize_tensor(chunk_to_send), step)

        payload = recv_chunk(in_sync, timeout_seconds)
        if payload is None:
            raise TimeoutError(f"Timed out waiting for allgather chunk: {in_sync}")

        chunks[recv_idx] = _deserialize_tensor(payload, device=shard.device)

    # Concatenate all chunks in rank order.
    result = torch.cat([c for c in chunks if c is not None])
    return result


def _serialize_tensor(tensor: torch.Tensor) -> bytes:
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def _deserialize_tensor(data: bytes, *, device: torch.device) -> torch.Tensor:
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location=device, weights_only=True)
