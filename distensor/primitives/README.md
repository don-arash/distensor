# Collective Primitives - Developer Guide

This module provides collective communication primitives for distributed training. This guide explains how to extend the module and integrate with the `comm` package for real distributed execution.

## Module Structure

```
distensor/primitives/
├── base.py             # Abstract base classes (extend these)
├── topology.py         # Network topology handling
├── allreduce.py        # AllReduce implementations
├── allgather.py        # AllGather implementations
├── scatter.py          # Scatter & Broadcast implementations
├── reducescatter.py    # ReduceScatter implementations
├── compression.py      # Gradient compression
├── registry.py         # Custom collective registration
└── __init__.py         # Public exports
```

## Extending Primitives

### Adding a New AllReduce Algorithm

1. **Subclass the appropriate base class** in a new or existing file:

```python
# distensor/primitives/allreduce.py

from distensor.primitives.base import AllReduceOp, CollectiveContext, ReduceOp

class MyNewAllReduce(AllReduceOp):
    """Brief description of the algorithm."""

    def __init__(self, reduce_op: ReduceOp = ReduceOp.SUM, my_param: int = 8) -> None:
        super().__init__(reduce_op)
        self.my_param = my_param

    @property
    def name(self) -> str:
        return "my_new_allreduce"

    @property
    def supports_async(self) -> bool:
        return True  # If your algorithm supports async execution

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute the collective operation.
        
        For simulation mode, 'all_tensors' may be passed in kwargs.
        For real distributed mode, use P2P communication (see below).
        """
        n = context.world_size
        if n == 1:
            return tensor.clone()

        # Simulation mode (for testing)
        all_tensors = kwargs.get("all_tensors")
        if all_tensors is not None:
            return self._apply_reduce(all_tensors)

        # NOTE: Real distributed execution is NOT implemented in distensor.primitives.
        # Use distensor.sync runtime collectives for production distributed execution.
        raise NotImplementedError(
            "Distributed execution is not implemented in distensor.primitives. "
            "Provide `all_tensors` for simulation or use distensor.sync runtime collectives."
        )

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        """Estimate execution time for scheduler."""
        topology = NetworkTopology.from_participants(context.participants)
        # Your algorithm-specific time model
        return ...
```

2. **Register in the algorithm registry**:

```python
# At the bottom of allreduce.py
ALLREDUCE_ALGORITHMS["my_new"] = MyNewAllReduce
```

3. **Update the factory function**:

```python
def create_allreduce(algorithm: str = "ring", ...) -> AllReduceOp:
    ...
    if algorithm == "my_new":
        my_param = kwargs.get("my_param", 8)
        return cls(reduce_op=reduce_op, my_param=my_param)
```

4. **Export from `__init__.py`** and add to `__all__`.

5. **Write tests** in `tests/primitives/test_allreduce.py`.

---

## Integrating with Comm Package

The primitives are designed to work with `distensor.comm` for real distributed execution. Currently, the `execute()` methods handle simulation mode; real distributed mode requires P2P communication.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Primitives Layer                         │
│  (AllReduce, AllGather, Scatter, etc. - algorithm logic)    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                       Comm Layer                             │
│  P2PManager, PeerConnection, Transport abstractions         │
└─────────────────────────────────────────────────────────────┘
```

### Example: Ring AllReduce with P2P Communication

Here's how to implement real distributed communication using the `comm` package:

```python
from typing import Any

import torch
from google.protobuf.message import Message

from distensor.comm import P2PManager, PeerConnection
from distensor.primitives.base import AllReduceOp, CollectiveContext, ReduceOp
from distensor.primitives.topology import NetworkTopology
from distensor.proto import common_pb2


class DistributedRingAllReduce(AllReduceOp):
    """Ring AllReduce with real P2P communication."""

    def __init__(
        self,
        reduce_op: ReduceOp = ReduceOp.SUM,
        p2p_manager: P2PManager | None = None,
    ) -> None:
        super().__init__(reduce_op)
        self._p2p = p2p_manager

    @property
    def name(self) -> str:
        return "distributed_ring_allreduce"

    def execute(
        self,
        tensor: torch.Tensor,
        context: CollectiveContext,
        **kwargs: Any,
    ) -> torch.Tensor:
        n = context.world_size
        if n == 1:
            return tensor.clone()

        my_rank = kwargs.get("my_rank", 0)
        peer_addresses = kwargs.get("peer_addresses", {})  # rank -> address

        # Get ring order from topology
        topology = NetworkTopology.from_participants(context.participants)
        ring = topology.get_ring_order()

        # Find neighbors in ring
        my_pos = ring.index(my_rank)
        prev_rank = ring[(my_pos - 1) % n]
        next_rank = ring[(my_pos + 1) % n]

        # Get or establish P2P connections
        prev_conn = self._get_connection(prev_rank, peer_addresses)
        next_conn = self._get_connection(next_rank, peer_addresses)

        # Split tensor into chunks
        chunks = list(torch.chunk(tensor, n, dim=0))

        # Phase 1: Reduce-Scatter (n-1 steps)
        for step in range(n - 1):
            send_idx = (my_rank - step) % n
            recv_idx = (my_rank - step - 1) % n

            # Send chunk to next neighbor
            self._send_tensor(next_conn, chunks[send_idx])

            # Receive chunk from previous neighbor
            received = self._recv_tensor(prev_conn, chunks[recv_idx].shape)

            # Reduce into local chunk
            chunks[recv_idx] = self._reduce_pair(chunks[recv_idx], received)

        # Phase 2: AllGather (n-1 steps)
        for step in range(n - 1):
            send_idx = (my_rank - step + 1) % n
            recv_idx = (my_rank - step) % n

            self._send_tensor(next_conn, chunks[send_idx])
            chunks[recv_idx] = self._recv_tensor(prev_conn, chunks[recv_idx].shape)

        # Reconstruct full tensor
        return torch.cat(chunks, dim=0)

    def _get_connection(
        self,
        peer_rank: int,
        peer_addresses: dict[int, str],
    ) -> PeerConnection:
        """Get or establish connection to peer."""
        peer_id = f"rank_{peer_rank}"
        conn = self._p2p.get_connection(peer_id)
        if conn is None:
            addr = peer_addresses[peer_rank]
            conn = self._p2p.connect_to_peer(peer_id, addr)
        return conn

    def _send_tensor(self, conn: PeerConnection, tensor: torch.Tensor) -> None:
        """Send tensor over P2P connection."""
        # Serialize tensor to protobuf message
        msg = common_pb2.TensorMetadata(
            shape=list(tensor.shape),
            dtype=str(tensor.dtype),
            numel=tensor.numel(),
            size_bytes=tensor.numel() * tensor.element_size(),
        )
        # In practice, you'd also send the tensor data
        conn.send(msg)

    def _recv_tensor(
        self,
        conn: PeerConnection,
        expected_shape: torch.Size,
    ) -> torch.Tensor:
        """Receive tensor over P2P connection."""
        msg = conn.receive(common_pb2.TensorMetadata)
        # In practice, reconstruct tensor from received data
        return torch.zeros(expected_shape)

    def _reduce_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Reduce two tensors."""
        match self.reduce_op:
            case ReduceOp.SUM:
                return a + b
            case ReduceOp.AVG:
                return (a + b) / 2
            case ReduceOp.MIN:
                return torch.minimum(a, b)
            case ReduceOp.MAX:
                return torch.maximum(a, b)
            case ReduceOp.PRODUCT:
                return a * b

    def estimate_time(
        self,
        tensor_size_bytes: int,
        context: CollectiveContext,
    ) -> float:
        topology = NetworkTopology.from_participants(context.participants)
        return topology.estimate_ring_time(tensor_size_bytes)
```

### Key Integration Points

| Primitives Component | Comm Component | Purpose |
|---------------------|----------------|---------|
| `CollectiveContext.participants` | `P2PManager.connect_to_peer()` | Establish connections |
| `Participant.worker_id` | `PeerConnection.peer_id` | Identify peers |
| `NetworkTopology` | `P2PManager.get_public_address()` | Discover connectivity |
| Tensor serialization | `PeerConnection.send/receive()` | Transfer data |

### Adding Proto Messages for Tensors

For efficient tensor transfer, add messages to `distensor/proto/common.proto`:

```protobuf
message TensorChunk {
  TensorMetadata metadata = 1;
  bytes data = 2;  // Serialized tensor data
  int32 chunk_index = 3;
  int32 total_chunks = 4;
}

message CollectiveRequest {
  string operation = 1;  // "allreduce", "allgather", etc.
  string algorithm = 2;  // "ring", "tree", etc.
  repeated TensorChunk tensors = 3;
}
```

Then run `make proto` to regenerate Python bindings.

---

## Testing

Run primitives tests:

```bash
uv run python -m unittest discover -t . -s tests/primitives -p 'test_*.py' -v
```

Run all tests:

```bash
make test
```

---

## Design Principles

1. **Simulation-first**: All algorithms work in simulation mode (single process with `all_tensors` kwarg) for testing.

2. **Time estimation required**: Every algorithm must implement `estimate_time()` for the scheduler.

3. **Topology-aware**: Use `NetworkTopology` for algorithm selection and optimization.

4. **Compression is orthogonal**: Use `CompressedAllReduce` wrapper rather than baking compression into algorithms.

5. **Registry for extensibility**: Custom algorithms register via `@register_collective` decorator.
