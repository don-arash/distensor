# ADR 0006: Hub→Worker Calls Must Use a Worker-Initiated Reverse Tunnel

- **Status:** Accepted
- **Date:** 2026-04-15
- **Deciders:** @don-arash

## Context

disTensor's control plane has two distinct call directions and they have very
different reachability requirements:

- **Worker → Hub.** A worker is a long-lived daemon that initiates a connection
  to the hub for `RegisterNode`, `HeartbeatNode`, allocation requests, etc. Any
  worker that can reach `hub:50051` (directly, via TCP proxy, behind any
  outbound NAT) can do this. This direction has been working fine since the
  beginning of the project.

- **Hub → Worker.** Several services on the hub side need to make active calls
  *back* to a worker after registration: `SyncService.GetSyncEvents` fans out
  to every worker for observability; future health probes, lifecycle commands
  ("drain this worker", "rotate credentials"), and admin operations would do
  the same. Today these calls go through `ClientManager` opening a direct gRPC
  channel to the address the worker registered as its `endpoint`.

The hub→worker direction is structurally fragile because the worker controls
what address it advertises, and that address has to be reachable *from the hub*
— not from the trainer, not from peer workers, not from the worker itself. For
a real provider on a home network behind CGNAT, no such address exists. We've
just added (in PR for #36) a `--advertise-host` / `--advertise-port` flag so
operators with a public-routable address can register it explicitly, but that
fix only helps deployments where such an address exists. The home-provider case
remains broken by construction.

This was discovered live during the first end-to-end test against the Railway
hub on 2026-04-15: the dp_only scenario completed training and gradient sync
successfully (because the trainer reached the workers via docker DNS and the
workers reached each other via P2P on the same docker bridge), but the
`SyncService.GetSyncEvents` fan-out from Railway timed out 4× per worker
because Railway cannot resolve `tui-provider-a:50052`. We patched around it by
making the trainer-side observability path call `WorkerService.GetSyncEvents`
directly on each worker — but that is a fix for one specific use case
(observability called from the trainer), not for the architectural problem
(any hub-initiated call to a worker behind NAT).

## Decision

Adopt a **worker-initiated long-lived bidirectional stream** as the only
sanctioned channel for hub→worker control-plane calls. Specifically:

1. Workers open a single bidirectional gRPC stream to the hub during
   registration (`MeshService.OpenControlChannel`, new RPC) and keep it alive
   for the worker's entire lifetime, with the same reconnect policy as the
   existing heartbeat loop.
2. Hub-side services that today call `WorkerClient.X(...)` directly are
   refactored to push a tagged request envelope down the appropriate worker's
   open stream and `await` a tagged response. The worker has a small
   dispatcher that demultiplexes envelopes onto the existing
   `compute.Heartbeat`, `compute.GetSyncEvents`, etc. handlers.
3. The hub maintains a `worker_id → open_stream` map keyed off the
   registration RPC's authentication context, so unauthenticated workers
   cannot impersonate or hijack each other's streams.
4. Direct hub→worker channels are deprecated. The `--advertise-host` /
   `--advertise-port` flags **stay** for the trainer→worker direction (which
   does not change) and for legacy/debug use, but the hub stops using them.
5. `SyncService.GetSyncEvents` (the existing hub-side fan-out) is rewritten
   on top of the reverse tunnel, so dashboard/admin callers continue to work.
   The trainer-side observability path added in PR #36 stays and remains the
   recommended path for trainer-driven traces, since it has no hub round
   trip at all.

## Consequences

### Positive

- Providers behind any kind of NAT, firewall, dynamic-IP residential
  network, or container bridge can be reached from the hub without
  configuration. The provider only needs outbound connectivity to the hub
  (the same property registration already requires).
- The set of operators who can sell compute on the network expands by one or
  two orders of magnitude, because "I have a static public IP" stops being a
  prerequisite.
- Eliminates an entire class of "registered but unreachable" bugs, including
  the silent partial-success in #33 (workers that register over Redis but
  whose Postgres write fails) — those bugs become loud because the absence
  of a control stream is observable and alertable.
- Hub-side admin operations (drain, rotate, expire) become possible at all,
  not just possible in the easy network topology.

### Negative

- Significant refactor on both sides. Every `WorkerClient.X(...)` call site
  on the hub becomes an envelope push; the worker's compute service grows a
  small dispatcher.
- The hub now holds N persistent streams in memory at all times, where N is
  the registered worker count. This is the same scaling pattern as
  long-poll-style C2 frameworks; we'll need to size the hub thread pool
  accordingly and add backpressure on the dispatcher queue.
- More state to debug. A worker that disconnects its control stream but
  keeps its heartbeat alive (or vice versa) is a new failure mode.
- Trainer-side fan-out (the trainer reaching workers directly) is unaffected
  and continues to work. But anyone reading the codebase for the first time
  now has to learn that there are *two* hub→worker mechanisms, not one.

### Neutral

- gRPC bidi streams are well-supported in every language we care about,
  including Python (which is what the hub and workers use today). No
  protocol gymnastics required.
- This is the same pattern used by every production C2 / device-management
  framework (Nebula, Tailscale's coordinator, AWS IoT Core, GitHub Actions
  self-hosted runners). The design risk is low.

## Alternatives considered

- **Status quo + harder advertising rules.** Reject. Requires every provider
  to have a publicly-routable address, which excludes most consumer hardware.
  The whole product premise is "decentralized training on heterogeneous
  consumer compute" — we cannot ship while this is broken.

- **Workers register a STUN-discovered public endpoint as their primary
  `endpoint`.** Reject. The current `public_endpoint` field is for the P2P
  port (50053) and even there it works only when both peers can punch
  through — no STUN trick gives the hub a route to a port that has no
  matching outbound flow. The compute port (50052) can't be reached this
  way at all.

- **Per-provider WireGuard / Tailscale tunnel between hub and workers.**
  Reject. Adds an out-of-band dependency, requires the operator to manage
  keys, and pushes our networking complexity onto an external project. Not
  appropriate for an open-source library that wants to be one-command
  installable.

- **Trainer-mediated relay** (hub asks the trainer to call the worker on its
  behalf). Reject. Couples the hub's lifecycle to whether a trainer is
  currently active, which is wrong for any admin operation that needs to
  work between training runs.

## References

- Code: `distensor/node/server.py:586` (current registration), `distensor/hub/services/sync.py` (current hub-side fan-out), `distensor/comm/grpc_client.py:653` (`WorkerClient`).
- Issues: #33 (silent partial-success on persistence), #34 (this issue).
- Related ADRs: `0001-driver-mediated-execution`, `0003-hub-cloud-split`.
