# Wire NAT traversal (STUN/TURN) into training P2P flows

**Priority:** High
**Component:** `distensor/comm/p2p.py`, `distensor/sync/`
**Labels:** `feature`, `networking`, `production`

## Problem

`comm/p2p.py` has a real STUN client (`query_stun()`, `_parse_stun_response()`, `STUNResponse`) and NAT traversal connection methods (`connect_with_nat_traversal()`, `connect_through_relay()`). `P2PConnectionManager` supports STUN server discovery, direct + NAT-traversed + TURN-relayed connection modes.

However, the actual training data plane ignores all of this. `sync/ring_allreduce.py`, `sync/ring_allgather.py`, and `sync/ring_reducescatter.py` use worker endpoints from topology assignment directly as gRPC addresses. `TPSyncExecutor` and `DPSyncExecutor` create P2P connections using direct gRPC channels, bypassing `P2PConnectionManager` entirely.

For a platform targeting consumer hardware across the internet (the stated goal), most participants will be behind NAT. Without wiring this in, the platform only works on networks with direct connectivity.

## Current flow (broken for NAT)

```
Hub assigns topology → worker endpoints (private IPs)
                     → sync executors create gRPC channels to private IPs
                     → connection fails if workers are behind NAT
```

## Required flow

```
Hub assigns topology → workers register public address via STUN
                     → topology includes public endpoints
                     → sync executors connect via P2PConnectionManager
                     → NAT traversal / TURN fallback as needed
```

## Requirements

- Workers query STUN at startup and report public address to hub
- Hub topology assignment includes public endpoints (not just private)
- `TPSyncExecutor`, `DPSyncExecutor`, `PPTransferExecutor` use `P2PConnectionManager` for peer connections
- Fallback chain: direct → NAT-traversed → TURN relay
- TURN relay address configurable (hub or external TURN server)

## Acceptance criteria

- [x] Workers report STUN-discovered public address during registration
- [x] Hub includes public endpoints in topology assignment
- [x] Sync executors use `P2PConnectionFactory` for all peer connections
- [ ] Integration test: two workers behind simulated NAT can complete AllReduce
- [ ] TURN fallback works when direct + NAT-traversal fail
- [x] Graceful degradation: if STUN fails, fall back to direct endpoints (LAN case)

## Files to touch

- `distensor/node/server.py` — STUN query at startup, report public addr
- `distensor/hub/registries/node.py` — store public endpoints
- `distensor/hub/registries/topology.py` — include public endpoints in assignment
- `distensor/sync/tp_sync.py` — use `P2PConnectionManager`
- `distensor/sync/dp_sync.py` — use `P2PConnectionManager`
- `distensor/sync/pp_transfer.py` — use `P2PConnectionManager`
- `distensor/comm/p2p.py` — may need async/connection pooling improvements
- Proto: may need to extend topology messages with public endpoint fields

## References

- Existing STUN/TURN code: `distensor/comm/p2p.py:115-390`
- Current direct P2P: `distensor/sync/ring_allreduce.py`
- NAT traversal design: RFC 8445 (ICE), RFC 5389 (STUN), RFC 5766 (TURN)
