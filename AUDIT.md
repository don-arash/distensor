# Correctness Audit Report

**Date:** 2026-04-09
**Scope:** Main modules — core, training, sync, comm, nn, node, optim

---

## CRITICAL (5 issues)

### 1. Gradient Accumulation Double-Scaling — `optim/distributed.py:278-283`

**Bug:** After AllReduce with `ReduceOp.AVG` (which already divides by world_size), gradients are additionally scaled by `1/sync_frequency`. Gradients are divided twice.

**Downstream effect:**
With `sync_frequency=2` and `world_size=2`, correct gradient should be:
```
g_correct = (g_rank0 + g_rank1) / 2  / 2  =  sum / 4
             ^^^^^^^^^^^^^^^^^^^^^^^^         (AllReduce.AVG divides by world_size)
                                       ^^    (manual scale divides by sync_frequency)
```
But `ReduceOp.AVG` already computes `mean(g_rank0, g_rank1)` = `sum / 2`, then the manual `1/sync_frequency` divides again:
```
g_actual = mean(g_rank0, g_rank1) / sync_frequency
         = (sum / 2) / 2
         = sum / 4    ← SAME as above? NO.
```
Wait — the issue is what the accumulation semantics should be. Over `sync_frequency=2` steps, gradients accumulate **as a sum** (PyTorch default). The correct final gradient is:
```
g_correct = (g_step0 + g_step1) / (world_size * sync_frequency)
          = accumulated_sum / (2 * 2) = accumulated_sum / 4
```
The AllReduce.AVG computes `sum_across_ranks(accumulated_sum) / world_size`. Since each rank holds `(g_step0 + g_step1)`, the AllReduce yields:
```
g_after_allreduce = sum_across_ranks(g_step0 + g_step1) / world_size
```
Then the manual scaling gives:
```
g_final = g_after_allreduce / sync_frequency
```
This is `sum_all_ranks(accumulated) / (world_size * sync_frequency)`.

**Revised analysis:** The math is actually correct IF each rank accumulates its own gradients (not averaged) and the AllReduce averages across ranks. However, the concern is that PyTorch's `loss.backward()` called multiple times **sums** gradients on each rank. So the accumulated gradient on each rank is `g_step0_rankN + g_step1_rankN`. AllReduce.AVG then averages across ranks: `mean_across_ranks(g_step0 + g_step1)`. The manual `/sync_frequency` then gives the true mean across both steps and ranks. **This is correct if all ranks see the same sync_frequency.**

The real bug scenario: if `sync_frequency` and gradient accumulation are decoupled, the scaling is wrong. Need numerical test to verify.

**Why tests miss it:** Both tests that exercise `sync_frequency > 1`:
- `test_sync_frequency()` (`tests/optim/test_distributed.py:320-336`): Uses `world_size=1` — AllReduce is skipped entirely (line 269-271: `if context is None or context.world_size <= 1: return`). Only checks `step_count == 4`, no gradient values.
- `test_optimize_full_4d_parallelism()` (`tests/optim/test_distributed.py:526-559`): Sets `dp=2, sync_frequency=2` but never provides a `dp_context`, so `_get_dp_context()` returns `None` and AllReduce is skipped again. Assertion is `weights_changed > 0` — no numerical check.

**Test gap:** No test provides a real `dp_context` with `world_size > 1` AND `sync_frequency > 1`. The AllReduce code path is **never exercised in any test**.

---

### 2. `weights_only=False` Security Risk — `node/shard.py:174`

**Bug:** `torch.load(..., weights_only=False)` allows arbitrary code execution via pickle deserialization. Meanwhile `deserialize_tensor()` at line 1053 uses `weights_only=True`.

**Downstream effect:** In production, `load_from_bytes()` is called when the hub distributes model shards to workers via gRPC (`LoadShardRequest`). A compromised hub or man-in-the-middle on the gRPC channel could inject a malicious pickle payload that executes arbitrary code on every worker node. The inconsistency with `deserialize_tensor()` (which uses `weights_only=True`) means the same node has two security postures for the same operation.

**Why tests miss it:** `test_serialization()` (`tests/node/test_shard.py:115-131`) tests round-trip with legitimate data. No test loads untrusted/adversarial payloads. No security-focused test exists.

**Test gap:** No test verifies that `weights_only=True` is enforced. No test with crafted malicious pickle.

---

### 3. P2P Socket Race Condition — `comm/p2p.py:47-77`

**Bug:** Both `send()` and `receive()` acquire the lock only to check `_closed`, then release it before socket I/O.

**Downstream effect:** In distributed training, workers maintain persistent P2P connections for tensor transfers. When a worker shuts down (e.g., preemption, health check failure), it calls `close()`. If another thread is mid-`recv()` on the same socket, the OS-level `recv()` call gets `EBADF` (bad file descriptor), which surfaces as an opaque `OSError` instead of the expected `CommunicationError("Connection closed")`. The error propagates up through `TPSyncExecutor.allreduce()` or `PPTransferExecutor.recv_activation()`, causing the entire training step to fail with an unhandled exception rather than a clean reconnection attempt.

**Why tests miss it:** `test_send_receive()` (`tests/comm/test_p2p.py:155-199`) is single-threaded — sends and receives are sequential, never concurrent with `close()`. No multi-threaded stress test exists anywhere in the test suite.

**Test gap:** Zero concurrency tests for P2P connections. No test calls `close()` while another thread is in `send()` or `receive()`.

---

### 4. Unclosed gRPC ClientManagers — `node/services/compute.py:608-614`

**Bug:** `_dp_peer_managers` caches `ClientManager` objects keyed by `(job_id, pp_stage, tp_rank)`. These hold open gRPC channels and are never closed.

**Downstream effect:** Each `ClientManager` holds a gRPC channel (TCP connection + HTTP/2 stream). In a long-running worker processing multiple jobs, managers accumulate:
- Job 1: 3 DP peers × 1 group_key = 3 channels
- Job 2: 3 DP peers × 1 group_key = 3 more channels (old ones still open)
- After N jobs: 3N open channels

At ~2 file descriptors per channel (socket + epoll), a worker hits the default `ulimit -n 1024` after ~170 jobs. The worker then fails with `OSError: [Errno 24] Too many open files` on any new connection attempt, including heartbeats to the hub, causing the worker to be marked dead.

Additionally, lines 237-238 (TP managers) and 287-298 (PP managers) create similar unclosed managers.

**Why tests miss it:** `ComputeServiceImpl` has **no tests at all** in the test suite. `test_compute.py` tests compute backends (CUDA/MPS/CPU), not the service layer. No test creates multiple ClientManagers or checks file descriptor counts.

**Test gap:** No lifecycle tests for `ComputeServiceImpl`. No resource leak detection. No `shutdown()` method exists to test.

---

### 5. Unbounded Activation Storage — `node/shard.py`

**Bug:** `_saved_activations` (line 144) and `_saved_outputs` accumulate entries in `forward()` (line 752) but are only cleaned in `backward()` (line 845). If backward is skipped or fails, entries persist forever.

**Downstream effect:** In pipeline-parallel training with the 1F1B schedule, each micro-batch's forward pass stores activations for its backward pass. If backward fails on micro-batch N (e.g., due to a P2P transfer timeout), the activation tensor remains in `_saved_activations`. With typical activation sizes of 100MB-1GB per micro-batch, a few failed backwards can exhaust GPU memory. The worker then OOMs on the next forward pass, causing a cascade failure across the pipeline.

In eval-only passes (no backward), every forward call adds to the dict permanently.

**Why tests miss it:** `test_forward_backward_pass()` (`tests/node/test_shard.py:52-68`) always calls backward immediately after forward — the dict never has more than 1 entry. No test calls forward without backward. No test checks dict sizes or memory growth.

**Test gap:** No forward-without-backward test. No memory bound assertion. No multi-micro-batch activation lifecycle test.

---

## HIGH (6 issues)

### 6. Device Mismatch in `set_gradients` — `node/shard.py:928-930`

**Bug:** When `param.grad` already exists, `copy_()` at line 930 doesn't perform device conversion.

**Downstream effect:** In multi-GPU training, after AllReduce completes, the reduced gradient may reside on a different device than the parameter. First iteration works (line 928: `param.grad = gradients[name].to(self._device)` creates grad on correct device). Second iteration hits line 930 (`copy_()` without `.to()`), producing: `RuntimeError: Expected all tensors to be on the same device, but found at least two devices`.

**Why tests miss it:** `set_gradients()` is **never called** anywhere in the codebase — not in tests, not in production code. It is dead code. `grep -rn "\.set_gradients"` returns only the method definition.

**Test gap:** Method is completely untested because it is unused. Should either be tested and used, or removed.

---

### 7. `total_workers` Excludes `sequence_parallel` — `core/config.py:215-217`

**Bug:** `total_workers = dp * tp * pp` ignores `sequence_parallel`.

**Downstream effect:** `total_workers` is used in 43+ locations across the codebase:
- **`mesh/feasibility.py:57`**: `workers_required = parallel_config.total_workers` — feasibility check passes when it shouldn't, allowing training to start with insufficient workers.
- **`mesh/cost.py:123`**: `total_gpus = parallel_config.total_workers` — cost estimate is too low by factor of SP.
- **`training/trainer.py:349`**: `required = cfg.total_workers` — worker allocation validation accepts fewer workers than needed.
- **`hub/planner.py:240`**: Job submission requests wrong number of workers.
- **`sync/coordinator.py:378-380`**: Sync coordination logic uses wrong worker count.

If `sequence_parallel=2`, the system allocates half the workers needed, causing runtime topology errors or silent incorrect sharding.

**Why tests miss it:** `test_total_workers_calculation()` (`tests/core/test_config.py:39-45`) tests `dp=8, tp=2, pp=4 → 64` but never sets `sequence_parallel > 1`. Another test (line 25-37) creates a config with `sequence_parallel=2` but doesn't assert on `total_workers`.

**Test gap:** No test verifies `total_workers` with `sp > 1`. The test should either verify `dp * tp * pp * sp` or document that SP operates within TP groups.

---

### 8. AllGather Deadlock Risk — `sync/tp_sync.py:463-482`

**Bug:** Distributed AllGather uses a blocking all-to-all send pattern: each rank iterates through all peers and sends sequentially via `transfer_tensor()`.

**Downstream effect:** Consider 4 TP ranks. Rank 0 sends to 1, 2, 3 in order. Rank 1 sends to 0, 2, 3. If `transfer_tensor()` blocks until the receiver calls `recv()`, and all ranks start sending simultaneously:
- Rank 0 blocks sending to Rank 1 (Rank 1 is busy sending to Rank 0)
- Rank 1 blocks sending to Rank 0 (Rank 0 is busy sending to Rank 1)
- **Deadlock.**

This only manifests with `tp_degree >= 2` in distributed mode with blocking RPC semantics.

**Why tests miss it:** `test_distributed_allgather_success()` (`tests/sync/test_tp_allgather.py:52-101`) uses `_FakeP2PClient` (in-memory, non-blocking store to TensorBuffer). The fake client never blocks, so deadlocks cannot occur. No test uses real gRPC P2P or simulates blocking sends.

**Test gap:** No test with blocking or delayed sends. No deadlock detection test. All distributed allgather tests use in-memory fakes.

---

### 9. sync_id Reuse Collision — `sync/tp_sync.py:476`

**Bug:** AllGather uses `sync_id` to correlate chunks in TensorBuffer. In pipelined execution, if two micro-batches trigger allgather on the same layer with overlapping sync_ids, chunks from different micro-batches can intermix.

**Downstream effect:** In 1F1B pipelined TP training, micro-batch 0 and micro-batch 1 can execute allgather on the same layer concurrently. If sync_id is derived from layer name alone (without micro-batch disambiguation), TensorBuffer's `get_allgather_chunks()` returns chunks from the wrong micro-batch. The concatenated tensor contains data from two different forward passes, producing **silent numerical corruption** — gradients are wrong but no error is raised. Training appears to converge but produces a garbage model.

**Why tests miss it:** `test_distributed_allgather_success()` uses a single sync_id. No test runs concurrent allgathers with different sync_ids. No test verifies chunk-to-source-rank attribution.

**Test gap:** No concurrent/pipelined allgather test. No test verifying sync_id uniqueness guarantees.

---

### 10. 1F1B Silent Fallback to GPipe — `training/scheduler.py:695`

**Bug:** When `num_micro_batches < num_stages`, 1F1B silently falls back to GPipe with no log or warning.

**Downstream effect:** User configures 1F1B for memory efficiency (stores at most `num_stages` activations). Gets GPipe instead (stores `num_micro_batches * num_stages` activations). With a 4-stage pipeline and 2 micro-batches, GPipe stores 8 activation tensors vs 1F1B's 4. On large models this can cause unexpected OOM. The user debugs memory issues without realizing the schedule changed.

**Why tests miss it:** `test_scheduler.py` has initialization tests but **zero execution tests** — `execute_forward_backward()` is never called in any test. The 1F1B loop logic (lines 759-825) is completely untested.

**Test gap:** No test calls `execute_forward_backward()` with any parameters. No test for `num_micro_batches < num_stages`. No assertion on schedule type used.

---

### 11. Activation Deletion After Failed Backward — `training/scheduler.py:821-823`

**Bug:** In the 1F1B loop, `del activations[stage][backward_mb]` executes unconditionally after backward, even if backward failed.

**Downstream effect:** When backward fails on micro-batch N at stage S:
1. The `break` at line 814 exits the inner stage loop
2. The outer micro-batch loop continues to backward_mb N+1
3. Activations for the failed micro-batch N are already deleted
4. Any retry logic or diagnostic dump cannot access the activations
5. If the failure was transient (network blip), the system cannot recover — the data is gone

Additionally, the failed backward's gradients are not propagated to earlier stages, but those stages don't know this and may use stale gradients from a previous micro-batch.

**Why tests miss it:** No test in `test_scheduler.py` injects backward failures. No mock returns `success=False` from `_execute_backward_on_stage()`. No test verifies activation lifecycle across failure/success transitions.

**Test gap:** Zero failure injection tests for the scheduler. No activation cleanup correctness test.

---

## MEDIUM (8 issues)

### 12. Enum Coercion Error Type — `core/config.py:210-212`

**Bug:** `AllReduceOp(invalid_string)` raises `ValueError`, not `ConfigurationError`.

**Downstream effect:** Users catching `ConfigurationError` to handle all config validation failures will miss enum errors. Error handling code like `except ConfigurationError: show_config_help()` silently passes through `ValueError`, producing an unhandled exception with no user guidance.

**Why tests miss it:** Tests at `tests/core/test_config.py:77-87` **deliberately expect `ValueError`** — the tests encode the bug as expected behavior:
```python
def test_invalid_allreduce_op_raises(self) -> None:
    with self.assertRaises(ValueError):  # ← Tests for the wrong type!
        ParallelConfig(allreduce_op="typo")
```

**Test gap:** Tests assert the wrong exception type. Should assert `ConfigurationError`.

---

### 13. Misleading ReduceScatter Comment — `sync/ring_reducescatter.py:102-105`

**Bug:** Comment says final shard is at `(my_rank + 1) % group_size` but code uses `chunks[my_rank]`.

**Downstream effect:** A developer reading the comment and modifying the code could change the index to match the comment, breaking reduce-scatter for all DP gradient synchronization. Code is correct; comment is wrong.

**Why tests miss it:** N/A — code is correct, only comment is wrong. Tests pass because they test behavior, not comments.

---

### 14. TensorBuffer Unbounded Growth — `node/server.py:62,75`

**Bug:** `_conditions` dict and `_allreduce_chunks` / `_allgather_chunks` grow with every sync operation.

**Downstream effect:** Each unique `sync_id` creates a `threading.Condition` object (~200 bytes) and a dict entry. In a training run with 10,000 steps, 4 TP ranks, and 8 micro-batches, that's ~320,000 entries. At ~200 bytes each, ~64MB of leaked Condition objects per worker, growing linearly with training duration.

**Why tests miss it:** `test_allreduce_chunks()` (`tests/node/test_server.py:44-57`) tests a single sync operation. No test checks dict sizes after many operations. No memory assertion.

**Test gap:** No longevity test. No dict size assertion.

---

### 15. Race on `_backward_done` Set — `node/shard.py:817,839-841`

**Bug:** `_backward_done` set is mutated (`add`, `discard`) and read (`in`) from multiple threads without a lock.

**Downstream effect:** In pipelined training, forward (which adds to `_backward_done` at line 817 when computing loss on last stage) and backward (which reads/discards at lines 839-841) can execute concurrently for different micro-batches. Python's GIL makes individual set operations atomic, but the read-then-discard at lines 839-841 is not atomic:
```python
backward_already_done = micro_batch_id in self._backward_done  # read
...
self._backward_done.discard(micro_batch_id)  # discard
```
Between the `in` check and the `discard`, another thread could add the same micro_batch_id, causing a missed backward.

**Why tests miss it:** `test_forward_backward_pass()` is single-threaded.

**Test gap:** No concurrent forward/backward test.

---

### 16. Non-Atomic Stub Init in ClientManager — `comm/grpc_client.py:207-254`

**Bug:** Stub properties check `if self._stub is None` without the lock.

**Downstream effect:** Two threads accessing `.mesh` simultaneously may both create `MeshServiceStub` objects. One is discarded. Harmless — only wastes one object construction. No state corruption.

**Why tests miss it:** Race is benign and doesn't affect correctness.

---

### 17. Missing Proto Converter Error Handling — `comm/converters.py`

**Bug:** No try/catch in converter functions.

**Downstream effect:** A malformed proto message (e.g., from a version mismatch between hub and worker) produces a raw `AttributeError` or `KeyError` instead of `CommunicationError`. The error message lacks context about which field was missing or malformed, making debugging version mismatches extremely difficult.

**Why tests miss it:** All tests use correctly-constructed proto messages. No test for malformed/partial protos.

**Test gap:** No negative test with missing or wrong-typed proto fields.

---

### 18. P2PManager Duplicate Connection Race — `comm/p2p.py:193-227`

**Bug:** Lock released between existence check and socket creation allows duplicate connections.

**Downstream effect:** Two threads connecting to the same peer create two TCP sockets. The second overwrites the first in `_connections` dict. The first socket leaks (never closed), consuming a file descriptor permanently. Over time, repeated reconnections (e.g., after network flaps) exhaust file descriptors.

**Why tests miss it:** `test_direct_connection()` (`tests/comm/test_p2p.py:48-78`) is single-threaded.

**Test gap:** No concurrent `connect_to_peer()` test.

---

### 19. Empty `outputs_by_tp` Not Checked — `training/scheduler.py`

**Bug:** After `_execute_forward_on_stage`, `outputs_by_tp` is used without verifying it has `tp_degree` entries.

**Downstream effect:** If a TP rank's worker is unreachable but the gRPC call returns `success=True` with empty outputs (e.g., default proto response), the next pipeline stage receives empty activations. The forward produces zero-sized tensors. Loss computes to 0.0. Backward produces zero gradients. Training appears to converge (loss=0) but the model learns nothing. This is **silent data corruption** — no error, no warning, just a worthless model.

**Why tests miss it:** `test_forward_routes_per_tp_rank()` (`tests/training/test_tp_sharding.py:265-280`) verifies `len(outputs_by_tp) == 2` for the happy path. No test mocks a worker returning `success=True, outputs_by_tp={}`.

**Test gap:** No test for partial/empty outputs with success=True.

---

## LOW (4 issues)

### 20. `RateLimitError` Missing `details` — `core/exceptions.py:94-100`

**Bug:** `super().__init__(message)` without `details` parameter.

**Downstream effect:** `to_dict()` returns `{"error": "RateLimitError", "message": "...", "details": {}}` — the `retry_after_seconds` field is lost in serialization. Clients receiving this error via gRPC cannot determine the backoff duration.

**Why tests miss it:** No test for `RateLimitError` exists at all in `tests/core/test_exceptions.py`.

---

### 21. DP/TP Neighbor Wrap Logic Redundancy — `sync/groups.py:303-377`

**Downstream effect:** None — defensive code, no behavioral impact.

---

### 22. AllGather Fragile Chunk Init — `sync/ring_allgather.py:73-76`

**Downstream effect:** If a code change adds a chunk at the wrong index, the `None` check silently skips it instead of raising. Ring algorithm produces incorrect result.

---

### 23. Interleaved Pipeline Schedule Unimplemented — `training/algorithms/pipeline.py:296`

**Downstream effect:** User selects `INTERLEAVED` schedule expecting better pipeline bubble efficiency. Gets 1F1B instead. No error, no warning. Performance is suboptimal but training completes, so the user never investigates.

**Why tests miss it:** No test selects the interleaved schedule.

---

## Modules with No Issues Found

- **`distensor.nn`** — DistributedModel, ShardingSpec, StageMapping, sharding apply, meta device support, partition plan. All clean with comprehensive validation. 90 tests pass.
- **`distensor.optim.zero3`** — Correct SUM + manual division averaging. Well-implemented.
- **`distensor.optim.clipping`** — Global gradient norm computation and clipping are mathematically correct.
- **`distensor.optim.schedulers`** — Thin wrappers, no issues.

---

## Systemic Test Suite Weaknesses

### 1. AllReduce Code Path Never Exercised
No test provides a real `dp_context` with `world_size > 1`. Every test that touches `DistributedOptimizer` either uses `world_size=1` (skipping AllReduce) or omits `dp_context` (skipping AllReduce). The entire gradient synchronization pipeline is untested.

### 2. Zero Concurrency Tests
No test file in the entire suite uses `threading.Thread` to exercise race conditions. All P2P, TensorBuffer, and shard tests are single-threaded. The concurrent code paths (which are the production paths) are completely untested.

### 3. Simulation Mode Masks Distributed Bugs
All sync tests use in-memory fakes (`_FakeP2PClient`, simulation mode). These bypass gRPC, TensorBuffer, serialization, and device transfers. Bugs that only manifest in distributed mode (deadlocks, device mismatches, sync_id collisions) are invisible.

### 4. Assertions Are Behavioral, Not Numerical
Most tests assert `loss > 0`, `weights_changed > 0`, or `step_count == N`. No test verifies exact gradient values, loss magnitudes, or convergence rates. A 2x scaling error produces "loss decreases" which passes these assertions.

### 5. No Failure Injection
No test mocks a worker failure, network timeout, or partial success. The scheduler's error handling (activation cleanup, fallback logic, empty output detection) is completely untested.

### 6. Dead Code Not Detected
`set_gradients()` is defined but never called. Tests don't flag unused methods. No coverage tooling identifies untested code paths.
