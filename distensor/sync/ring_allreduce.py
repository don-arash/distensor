"""Ring AllReduce over P2P transfers.

This module provides a minimal, production-ready ring AllReduce implementation
that can run over the existing P2P transfer protocol:

- Sender uses `P2PService.TransferTensor` (unary) to send a chunk to the next rank.
- Receiver stores the chunk in its local `TensorBuffer` keyed by `sync_id`.
- Receiver-side code waits for the chunk via `TensorBuffer.get_allreduce_chunk`.

The implementation is intentionally narrow and explicit: it supports SUM/MEAN
reductions for dense tensors and is used for DP gradient sync and TP sync.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import torch

from distensor.primitives import ReduceOp

SendChunkFn = Callable[[int, str, bytes, int], None]
RecvChunkFn = Callable[[str, float], bytes | None]


def ring_allreduce(
    tensor: torch.Tensor,
    *,
    group_size: int,
    my_rank: int,
    send_chunk: SendChunkFn,
    recv_chunk: RecvChunkFn,
    reduce_op: ReduceOp = ReduceOp.SUM,
    sync_id: str,
    timeout_seconds: float = 30.0,
) -> torch.Tensor:
    """AllReduce a tensor across ranks using a ring algorithm.

    Args:
        tensor: Local tensor to reduce. Must be a dense CPU/GPU tensor.
        group_size: Total number of ranks in the group.
        my_rank: Local rank in the group, in [0, group_size).
        send_chunk: Callback to send bytes to a target rank. Signature:
            (target_rank, chunk_sync_id, payload_bytes, micro_batch_id) -> None.
        recv_chunk: Callback to receive bytes for a given chunk_sync_id. Signature:
            (chunk_sync_id, timeout_seconds) -> bytes | None.
        reduce_op: Reduction op. Supports SUM and AVG/MEAN.
        sync_id: Base sync id to namespace this allreduce.
        timeout_seconds: Timeout per expected chunk receive.

    Returns:
        Reduced tensor, identical across ranks.

    Raises:
        ValueError: If arguments are invalid.
        TimeoutError: If a required chunk does not arrive in time.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if not (0 <= my_rank < group_size):
        raise ValueError(f"my_rank must be in [0, {group_size}), got {my_rank}")
    if group_size == 1:
        return tensor
    if reduce_op not in (ReduceOp.SUM, ReduceOp.AVG):
        raise ValueError(f"Unsupported reduce_op for ring_allreduce: {reduce_op}")

    # Work on a flat view (pad to equal chunks).
    flat = tensor.flatten()
    numel = flat.numel()
    chunk_size = (numel + group_size - 1) // group_size
    padded_numel = chunk_size * group_size

    if padded_numel > numel:
        padded = torch.zeros(padded_numel, dtype=flat.dtype, device=flat.device)
        padded[:numel] = flat
        flat = padded

    chunks = list(flat.chunk(group_size))

    send_to = (my_rank + 1) % group_size
    recv_from = (my_rank - 1 + group_size) % group_size

    # Phase 1: Reduce-scatter.
    for step in range(group_size - 1):
        send_idx = (my_rank - step) % group_size
        recv_idx = (my_rank - step - 1) % group_size

        out_sync = f"{sync_id}_rs_{step}_{my_rank}_to_{send_to}"
        in_sync = f"{sync_id}_rs_{step}_{recv_from}_to_{my_rank}"

        send_chunk(send_to, out_sync, _serialize_tensor(chunks[send_idx]), step)

        payload = recv_chunk(in_sync, timeout_seconds)
        if payload is None:
            raise TimeoutError(f"Timed out waiting for allreduce chunk: {in_sync}")

        received = _deserialize_tensor(payload, device=tensor.device)
        # IMPORTANT: do NOT mutate chunk() views in-place.
        # In autograd-tracked graphs, chunk() returns multiple views; in-place ops on those
        # views are forbidden (PyTorch raises: "Output of SplitBackward0 is a view...").
        # Use out-of-place add and rebind the slot.
        chunks[recv_idx] = chunks[recv_idx] + received

    # Phase 2: All-gather.
    for step in range(group_size - 1):
        send_idx = (my_rank - step + 1) % group_size
        recv_idx = (my_rank - step) % group_size

        out_sync = f"{sync_id}_ag_{step}_{my_rank}_to_{send_to}"
        in_sync = f"{sync_id}_ag_{step}_{recv_from}_to_{my_rank}"

        send_chunk(send_to, out_sync, _serialize_tensor(chunks[send_idx]), step + group_size)

        payload = recv_chunk(in_sync, timeout_seconds)
        if payload is None:
            raise TimeoutError(f"Timed out waiting for allreduce chunk: {in_sync}")

        chunks[recv_idx] = _deserialize_tensor(payload, device=tensor.device)

    result_flat = torch.cat(chunks)[:numel]
    result = result_flat.view(tensor.shape)
    if reduce_op == ReduceOp.AVG:
        result = result / group_size
    return result


def _serialize_tensor(tensor: torch.Tensor) -> bytes:
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return buffer.getvalue()


def _deserialize_tensor(data: bytes, *, device: torch.device) -> torch.Tensor:
    buffer = io.BytesIO(data)
    return torch.load(buffer, map_location=device, weights_only=True)


