# Checkpoint streaming — wiring gap

**Status (2026-04-09):** Not wired. CLAUDE.md and the architecture docs describe
"checkpoint streaming" as part of the data plane (P2P), but no streaming RPC
exists anywhere in the stack. Today checkpointing is whole-shard unary gRPC.

## Evidence

### Proto — no `stream` keyword on any checkpoint RPC
- `distensor/proto/checkpoint.proto` (240 lines): defines only unary
  request/response messages for checkpoint operations.
- `distensor/proto/services.proto:195-206`: `CheckpointService` declares zero
  streaming methods.

### Hub — `CheckpointService` registered but mostly stubs
- `distensor/hub/server.py:183`:
  `add_CheckpointServiceServicer_to_server()` registers the service.
- `distensor/hub/services/checkpoint.py`:
  - `SaveCheckpoint()` (125-159) — logs and writes a registry entry; does not
    orchestrate any worker-side save.
  - `LoadCheckpoint()` (161-187) — looks up the registry entry only.
  - `ListCheckpoints()` / `DeleteCheckpoint()` — basic registry ops.

### Worker — unary shard RPCs, prepare/finalize are stubs
- `distensor/node/services/compute.py`:
  - `SaveCheckpointShard()` (979-1067) — implemented, **unary**.
  - `LoadCheckpointShard()` (1069-1141) — implemented, **unary**.
  - `PrepareCheckpoint()` (1143-1155) — stub returning `"ready"`.
  - `FinalizeCheckpoint()` (1157-1170) — stub returning `"success"`.

### Client — only unary calls
- `distensor/checkpoint/distributed.py`: drives `SaveCheckpointShardRequest` /
  `LoadCheckpointShardRequest` as unary RPCs. No chunking, no streaming, no
  resumable transfer.

## Implications

- A "shard" is transferred as a single gRPC message. For real model sizes this
  hits gRPC's default 4 MB message limit unless the channel is configured with
  large `max_send/receive_message_length`, and even then it's a single blocking
  unary call with no progress reporting and no resumability.
- The hub never coordinates a multi-worker checkpoint barrier — `Save` /
  `Load` on the hub are bookkeeping only. There is no two-phase commit between
  `PrepareCheckpoint` → `SaveCheckpointShard` → `FinalizeCheckpoint`, even
  though the prepare/finalize RPCs exist as stubs.
- "Checkpoint streaming over the data plane (P2P)" claimed in CLAUDE.md is
  aspirational. Today there is no P2P transfer type for checkpoint payloads
  (`P2PService` handles activations, gradients, allreduce, allgather — not
  checkpoints).

## What "wiring it up" would mean

Rough sketch, not a plan:

1. **Proto**: add a streaming RPC, e.g.
   `rpc SaveCheckpointShardStream(stream CheckpointChunk) returns (SaveAck);`
   and a matching `LoadCheckpointShardStream`. Chunks carry `(shard_id, offset,
   bytes, eof)`.
2. **Worker**: implement chunked write into the local store and chunked read
   back out. Drop the unary versions or keep as a thin wrapper.
3. **Hub**: turn `Prepare`/`Save`/`Finalize` into a real barrier — gather
   per-worker readiness, collect shard manifests, only mark the checkpoint
   committed once every worker has finalized.
4. **Client (`checkpoint/distributed.py`)**: switch to streaming, surface
   progress, support resume on partial failure.
5. **Optional data-plane path**: if the goal really is P2P (worker → worker
   for replication, or worker → object storage proxy), add a
   `TRANSFER_TYPE_CHECKPOINT` to `P2PService` and route bulk bytes there
   instead of through the hub control plane.

## Why this matters

Anything that claims to support "large model" checkpointing will hit the
unary-message ceiling almost immediately. This is a latent correctness/scale
bug, not just a missing feature — the current code path will silently work for
toy shards in the sandbox and fail the moment a real shard exceeds the gRPC
message size.
