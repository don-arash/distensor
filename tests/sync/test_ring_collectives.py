"""Tests for ring AllGather and ReduceScatter collectives."""

from __future__ import annotations

import pytest
import torch

from distensor.primitives import ReduceOp
from distensor.sync.ring_allgather import ring_allgather
from distensor.sync.ring_reducescatter import ring_reducescatter


class MockP2PNetwork:
    """Mock P2P network for testing ring collectives.

    Simulates a fully connected network where all ranks can exchange data.
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._buffers: dict[str, bytes] = {}

    def create_send_fn(self, my_rank: int):
        """Create a send function for a specific rank."""
        del my_rank

        def send_chunk(target_rank: int, sync_id: str, payload: bytes, step: int) -> None:
            del target_rank
            del step  # unused
            # Store payload keyed by sync_id
            self._buffers[sync_id] = payload

        return send_chunk

    def create_recv_fn(self, my_rank: int):
        """Create a receive function for a specific rank."""
        del my_rank

        def recv_chunk(sync_id: str, timeout_seconds: float) -> bytes | None:
            del timeout_seconds  # We don't actually wait in the mock
            return self._buffers.get(sync_id)

        return recv_chunk


def _run_ring_allgather_simulation(
    shards: list[torch.Tensor],
    world_size: int,
) -> list[torch.Tensor]:
    """Run ring AllGather simulation across all ranks.

    This simulates what would happen in a real distributed setup by
    executing the algorithm step-by-step for each rank.

    Args:
        shards: List of local shards, one per rank.
        world_size: Number of ranks.

    Returns:
        List of gathered tensors, one per rank (should all be identical).
    """
    # For a proper simulation, we need to interleave the operations
    # This is a simplified single-threaded simulation

    network = MockP2PNetwork(world_size)
    results = []

    # In a real ring, all ranks execute concurrently.
    # For simulation, we execute sequentially but the algorithm
    # is designed to work correctly in that case too.
    for rank in range(world_size):
        result = ring_allgather(
            shards[rank],
            group_size=world_size,
            my_rank=rank,
            send_chunk=network.create_send_fn(rank),
            recv_chunk=network.create_recv_fn(rank),
            sync_id="test_ag",
            timeout_seconds=5.0,
        )
        results.append(result)

    return results


def _run_ring_reducescatter_simulation(
    tensors: list[torch.Tensor],
    world_size: int,
    reduce_op: ReduceOp = ReduceOp.SUM,
) -> list[torch.Tensor]:
    """Run ring ReduceScatter simulation across all ranks.

    Args:
        tensors: List of full tensors to reduce, one per rank.
        world_size: Number of ranks.
        reduce_op: Reduction operation.

    Returns:
        List of reduced shards, one per rank.
    """
    network = MockP2PNetwork(world_size)
    results = []

    for rank in range(world_size):
        result = ring_reducescatter(
            tensors[rank],
            group_size=world_size,
            my_rank=rank,
            send_chunk=network.create_send_fn(rank),
            recv_chunk=network.create_recv_fn(rank),
            reduce_op=reduce_op,
            sync_id="test_rs",
            timeout_seconds=5.0,
        )
        results.append(result)

    return results


class TestRingAllGather:
    """Tests for ring_allgather."""

    def test_single_rank_returns_input(self) -> None:
        """Single rank should just return the flattened input."""
        shard = torch.tensor([1.0, 2.0, 3.0])
        result = ring_allgather(
            shard,
            group_size=1,
            my_rank=0,
            send_chunk=lambda *_: None,
            recv_chunk=lambda *_: None,
            sync_id="test",
        )
        torch.testing.assert_close(result, shard.flatten())

    def test_invalid_group_size_raises(self) -> None:
        """Group size <= 0 should raise ValueError."""
        shard = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="group_size"):
            ring_allgather(
                shard,
                group_size=0,
                my_rank=0,
                send_chunk=lambda *_: None,
                recv_chunk=lambda *_: None,
                sync_id="test",
            )

    def test_invalid_rank_raises(self) -> None:
        """Rank outside [0, group_size) should raise ValueError."""
        shard = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="my_rank"):
            ring_allgather(
                shard,
                group_size=2,
                my_rank=2,  # Invalid: should be 0 or 1
                send_chunk=lambda *_: None,
                recv_chunk=lambda *_: None,
                sync_id="test",
            )


class TestRingReduceScatter:
    """Tests for ring_reducescatter."""

    def test_single_rank_returns_input(self) -> None:
        """Single rank should just return the input."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        result = ring_reducescatter(
            tensor,
            group_size=1,
            my_rank=0,
            send_chunk=lambda *_: None,
            recv_chunk=lambda *_: None,
            sync_id="test",
        )
        torch.testing.assert_close(result, tensor)

    def test_invalid_group_size_raises(self) -> None:
        """Group size <= 0 should raise ValueError."""
        tensor = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="group_size"):
            ring_reducescatter(
                tensor,
                group_size=0,
                my_rank=0,
                send_chunk=lambda *_: None,
                recv_chunk=lambda *_: None,
                sync_id="test",
            )

    def test_invalid_rank_raises(self) -> None:
        """Rank outside [0, group_size) should raise ValueError."""
        tensor = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="my_rank"):
            ring_reducescatter(
                tensor,
                group_size=2,
                my_rank=-1,  # Invalid
                send_chunk=lambda *_: None,
                recv_chunk=lambda *_: None,
                sync_id="test",
            )

    def test_unsupported_reduce_op_raises(self) -> None:
        """Unsupported reduce op should raise ValueError."""
        tensor = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="reduce_op"):
            ring_reducescatter(
                tensor,
                group_size=2,
                my_rank=0,
                send_chunk=lambda *_: None,
                recv_chunk=lambda *_: None,
                reduce_op=ReduceOp.MAX,  # Not supported
                sync_id="test",
            )


class TestRingCollectivesInvariants:
    """Tests for mathematical invariants of ring collectives."""

    def test_allgather_then_reducescatter_roundtrip(self) -> None:
        """AllGather followed by ReduceScatter should recover original shards."""
        # This test verifies the relationship between AllGather and ReduceScatter
        world_size = 1  # Single rank for simplicity

        # Start with a shard
        original_shard = torch.tensor([1.0, 2.0, 3.0, 4.0])

        # AllGather (trivial for single rank)
        gathered = ring_allgather(
            original_shard,
            group_size=world_size,
            my_rank=0,
            send_chunk=lambda *_: None,
            recv_chunk=lambda *_: None,
            sync_id="test_ag",
        )

        # ReduceScatter (trivial for single rank)
        scattered = ring_reducescatter(
            gathered,
            group_size=world_size,
            my_rank=0,
            send_chunk=lambda *_: None,
            recv_chunk=lambda *_: None,
            sync_id="test_rs",
        )

        # Should recover original
        torch.testing.assert_close(scattered, original_shard)

    def test_reducescatter_sum_invariant(self) -> None:
        """ReduceScatter SUM should preserve total sum."""
        # For single rank, the sum is preserved trivially
        tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
        original_sum = tensor.sum()

        result = ring_reducescatter(
            tensor,
            group_size=1,
            my_rank=0,
            send_chunk=lambda *_: None,
            recv_chunk=lambda *_: None,
            reduce_op=ReduceOp.SUM,
            sync_id="test",
        )

        torch.testing.assert_close(result.sum(), original_sum)
