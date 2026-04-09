# Implement distributed checkpoint coordination and fault recovery

**Priority:** High
**Component:** `distensor/checkpoint/`, `distensor/hub/services/checkpoint.py`
**Labels:** `feature`, `checkpoint`, `reliability`

## Problem

Checkpoint support exists but is limited to local single-process save/load. The distributed path has critical gaps:

1. **Hub orchestration is stubbed**: `CheckpointService.SaveCheckpoint()` just writes a registry entry, `LoadCheckpoint()` just reads it. No coordination of worker-side saves. (See `plan/thoughts/checkpoint_streaming_gap.md` for full analysis.)

2. **Worker prepare/finalize are stubs**: `PrepareCheckpoint()` returns `"ready"` without doing anything, `FinalizeCheckpoint()` returns `"success"` without verifying.

3. **No barrier protocol**: There's no two-phase commit ensuring all workers save before a checkpoint is marked committed. A crash mid-save leaves a partial/corrupt checkpoint.

4. **No fault recovery**: No mechanism to detect a dead worker, reassign its work, and resume from the last good checkpoint. `TrainingState` dataclass exists in `checkpoint/manifest.py` but nothing reads it back to restart training.

5. **No streaming**: Shard transfer is unary gRPC — hits 4MB default limit. (Covered separately in `checkpoint_streaming_gap.md`.)

## Requirements

### Phase 1: Coordinated distributed save

- Hub `SaveCheckpoint` becomes a real orchestrator:
  1. `PrepareCheckpoint` → all workers (barrier: wait for all "ready")
  2. Workers save shards locally (or to object storage)
  3. Workers report shard manifests back to hub
  4. Hub validates all shards present, marks checkpoint committed
  5. `FinalizeCheckpoint` → all workers (cleanup temp files)
- If any worker fails during save, abort and clean up

### Phase 2: Coordinated load + resume

- Hub `LoadCheckpoint` restores training from a committed checkpoint:
  1. Load checkpoint manifest (which shards, which workers, training state)
  2. Assign shards to available workers (may be different workers than original)
  3. Workers load their shard
  4. Resume training from saved `TrainingState` (step, epoch, LR, data loader state)

### Phase 3: Fault detection + automatic recovery

- Hub detects worker failure (heartbeat timeout)
- Hub pauses training (barrier on remaining workers)
- Hub reassigns dead worker's role to a replacement (or shrinks topology)
- Resume from last committed checkpoint

## Acceptance criteria

- [ ] Hub coordinates multi-worker checkpoint save with barrier
- [ ] Partial save detected and cleaned up on failure
- [ ] Checkpoint manifest includes per-worker shard info
- [ ] Load checkpoint restores training state on potentially different workers
- [ ] `TrainingState` (step, epoch, LR) restored correctly
- [ ] Fault detection: hub detects dead worker within heartbeat timeout
- [ ] Training resumes from last checkpoint after worker failure
- [ ] Integration test: kill a worker mid-training, verify recovery

## Files to touch

- `distensor/hub/services/checkpoint.py` — real orchestration logic
- `distensor/node/services/compute.py` — real `PrepareCheckpoint` / `FinalizeCheckpoint`
- `distensor/checkpoint/distributed.py` — barrier protocol client-side
- `distensor/checkpoint/manifest.py` — extend for distributed shard mapping
- `distensor/hub/registries/node.py` — heartbeat-based failure detection
- `distensor/training/trainer.py` — resume-from-checkpoint in `fit()`
- `distensor/proto/checkpoint.proto` — may need new message types for shard manifests
- `tests/checkpoint/test_distributed_checkpoint.py` — new

## References

- `plan/thoughts/checkpoint_streaming_gap.md` — streaming gap analysis
- Current local checkpoint: `distensor/checkpoint/manager.py`
- Stub orchestration: `distensor/hub/services/checkpoint.py:125-187`
- Worker stubs: `distensor/node/services/compute.py:1143-1170`
- Training state: `distensor/checkpoint/manifest.py:121`
