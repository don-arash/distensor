# Implement distributed tree AllReduce (and other non-ring collectives)

**Priority:** Medium
**Component:** `distensor/sync/`, `distensor/primitives/`
**Labels:** `feature`, `communication`, `performance`

## Problem

`TreeAllReduce` exists in `primitives/allreduce.py:102` and `TreeAlgorithm` is registered in `training/algorithms/comm.py:98`, but `TreeAllReduce.execute()` only works in simulation mode (when `all_tensors` is passed). Without it, it calls `_require_simulation()` which raises `NotImplementedError`.

All real distributed collectives in `distensor/sync/` are ring-based:
- `sync/ring_allreduce.py`
- `sync/ring_allgather.py`
- `sync/ring_reducescatter.py`

There are no tree-based P2P implementations. Selecting `allreduce_op="tree"` in config will either fail at runtime or silently use ring (depending on the code path).

Similarly affected primitives: `TreeScatter`, `TreeBroadcast`, `TreeAllGather` — all simulation-only.

## Why tree matters

Ring AllReduce is bandwidth-optimal but latency-bound: O(n) steps. Tree AllReduce is O(log n) steps — better for:
- High-latency WAN links between heterogeneous consumer nodes (disTensor's target)
- Small tensors where per-step latency dominates over bandwidth
- Large world sizes where ring latency becomes the bottleneck

For a decentralized training platform targeting consumer hardware across the internet, tree collectives are arguably more important than ring.

## Requirements

- `distensor/sync/tree_allreduce.py` — tree-based AllReduce over P2P + TensorBuffer
  - Reduce phase: leaves send to parent, parent accumulates, recurse up
  - Broadcast phase: root sends result down the tree
  - Configurable branching factor (default 2)
- `distensor/sync/tree_allgather.py` — tree-based AllGather over P2P
- `distensor/sync/tree_reducescatter.py` — tree-based ReduceScatter over P2P
- `TPSyncExecutor` and `DPSyncExecutor` select the implementation based on algorithm config
- Topology-aware tree construction: use latency info from `primitives/topology.py` if available

## Acceptance criteria

- [ ] `sync/tree_allreduce.py` works over real P2P connections (not just simulation)
- [ ] `sync/tree_allgather.py` and `sync/tree_reducescatter.py` implemented
- [ ] Config `allreduce_op="tree"` works end-to-end in a sandbox scenario
- [ ] Unit tests with in-process transport (modeled on ring collective tests)
- [ ] ZeRO-3 with `allreduce_op="tree"` works (currently gated by compile-time constraint)
- [ ] Benchmark: tree vs ring latency for small tensors on 8+ workers

## Files to touch

- `distensor/sync/tree_allreduce.py` — new
- `distensor/sync/tree_allgather.py` — new
- `distensor/sync/tree_reducescatter.py` — new
- `distensor/sync/__init__.py` — export
- `distensor/sync/tp_sync.py` — algorithm dispatch
- `distensor/sync/dp_sync.py` — algorithm dispatch
- `distensor/training/compiler.py` — remove ring-only constraint for ZeRO
- `tests/sync/test_tree_collectives.py` — new

## References

- `distensor/sync/ring_allreduce.py` — reference implementation pattern
- `distensor/primitives/allreduce.py:102-172` — simulation-only tree
- `distensor/primitives/topology.py:286` — `estimate_tree_time()`
- `training/algorithms/comm.py:98` — `TreeAlgorithm` registry entry
