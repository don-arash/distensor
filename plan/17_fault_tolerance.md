# Plan 17: Fault Tolerance - Worker Failure & Recovery

## Overview

Define how the system handles worker failures during training. When a worker goes offline, the system must detect it, recover gracefully, and continue training with minimal disruption. **This is entirely a system responsibility** - the user's training loop should be unaware of failures.

---

## Objectives

1. Define failure detection mechanisms
2. Specify which stack layer handles each failure type
3. Design worker replacement strategy
4. Define checkpoint-based recovery
5. Establish failure boundaries (what kills the job vs. recovers)

---

## Key Principle: User Is Unaware of Failures

```python
# User's code - NO failure handling needed
for step, batch in enumerate(data_loader):
    result = model.forward_backward(batch)  # System handles failures internally
    optimizer.step()
    
# If worker fails during forward_backward():
#   - System detects failure
#   - System finds replacement worker
#   - System retries the step
#   - User sees slightly longer step time (or nothing at all)
```

---

## Failure Types & Handling

### Failure Classification

| Failure Type | Scope | Impact | Recovery Strategy |
|--------------|-------|--------|-------------------|
| **Single TP Worker** | One worker in TP group | Entire TP group blocked | Replace worker, reload shard, retry step |
| **Single PP Stage** | All TP workers in one stage | Pipeline blocked | Replace stage workers, retry step |
| **Single DP Replica** | One full pipeline replica | Other replicas unaffected | Replace replica, exclude from current step |
| **Multiple Workers** | Varies | Depends on topology | Checkpoint recovery if too many |
| **Coordinator** | Control plane | Job metadata at risk | Coordinator HA (separate concern) |

---

## Stack Responsibilities

### Layer 1: Worker Daemon (Detection)

**Heartbeat System:**
- Workers send heartbeats to coordinator every N seconds (e.g., 5s)
- Workers also send heartbeats to TP group peers (faster, e.g., 1s)
- Missing heartbeats trigger failure detection

**Self-Detection:**
- Worker detects own GPU errors (OOM, CUDA errors)
- Worker reports failure before going offline if possible
- Graceful shutdown vs. hard crash

### Layer 2: Coordinator Service (Orchestration)

**Failure Detection:**
- Heartbeat timeout → mark worker as SUSPECTED
- No response to probe → mark worker as FAILED
- Peer reports → immediate FAILED status

**Decision Making:**
- Assess impact of failure (which TP group? which PP stage? which DP replica?)
- Decide: retry step vs. checkpoint recovery
- Find replacement workers from pool

**Replacement Orchestration:**
- Allocate new worker(s) from available pool
- Send model shard to new worker
- Coordinate with surviving workers to resume

### Layer 3: Training Execution (Recovery)

**Step Retry:**
- If failure during `forward_backward()`:
  - Discard partial results from failed step
  - Wait for replacement worker(s)
  - Retry entire step from beginning

**State Recovery:**
- New worker loads model shard from WeightsSource or checkpoint
- New worker joins TP group / PP stage
- Resume training from last successful step

---

## Failure Scenarios & Recovery

### Scenario 1: Single TP Worker Fails

```
Before Failure:
  Stage 0, TP Group: [W0, W1]  ← W1 fails
  
Detection:
  - W0 notices W1 heartbeat missing (TP peer detection, ~1-2s)
  - W0 reports to coordinator
  
Recovery:
  1. Coordinator marks W1 as FAILED
  2. Coordinator finds replacement W1' from pool
  3. W1' downloads Stage 0 shard (from cache or WeightsSource)
  4. W1' joins TP group with W0
  5. Coordinator signals "retry step"
  6. forward_backward() retries from beginning
  
User Sees:
  - forward_backward() takes longer than usual
  - No exception, no code change needed
```

### Scenario 2: Entire PP Stage Fails

```
Before Failure:
  Stage 2 (TP: [W4, W5]) ← Both fail (e.g., same node crashed)
  
Detection:
  - Stage 1 notices no response when sending activations
  - Stage 3 notices no backward gradients arriving
  - Coordinator heartbeat timeout
  
Recovery:
  1. Coordinator marks Stage 2 as FAILED
  2. Coordinator allocates new Stage 2 workers [W4', W5']
  3. New workers download Stage 2 shards
  4. New workers join pipeline
  5. Retry step
  
User Sees:
  - forward_backward() takes longer
  - Possibly a warning log: "Stage 2 recovered, step retried"
```

### Scenario 3: One DP Replica Fails

```
Before Failure:
  DP Replicas: [R0, R1, R2, R3] ← R2 fails entirely
  
Detection:
  - Coordinator heartbeat timeout for all R2 workers
  
Recovery (Option A - Fast):
  1. Continue current step with R0, R1, R3 only
  2. Adjust gradient averaging: divide by 3 instead of 4
  3. Replace R2 workers in background
  4. R2' rejoins for next step
  
Recovery (Option B - Consistent):
  1. Abort current step
  2. Replace R2 workers
  3. Retry step with all 4 replicas
  
User Sees:
  - Option A: No delay, slightly different gradient this step
  - Option B: Step takes longer
```

### Scenario 4: Too Many Failures → Checkpoint Recovery

```
Trigger:
  - More than X% of workers fail simultaneously
  - Cannot find enough replacement workers
  - Cascading failures
  
Recovery:
  1. Coordinator pauses job
  2. Wait for workers to become available
  3. Load from last checkpoint
  4. Resume training from checkpoint step
  
User Sees:
  - forward_backward() raises RecoveryInProgressError (catchable)
  - Or: blocks until recovery complete
  - Training resumes from checkpoint (some steps lost)
```

---

## Configuration

### JobConfig Fault Tolerance Settings

```python
job_config = ds.JobConfig(
    # Failure detection
    heartbeat_interval_seconds=5,
    heartbeat_timeout_seconds=15,
    
    # Recovery behavior
    max_step_retries=3,                    # Retry step N times before failing
    allow_partial_dp=True,                 # Continue with fewer DP replicas
    checkpoint_on_failure=True,            # Save checkpoint before recovery
    
    # Failure thresholds
    max_simultaneous_failures=0.25,        # >25% fails → checkpoint recovery
    min_workers_to_continue=None,          # Or explicit minimum
)
```

### User Callbacks (Optional)

```python
# Optional: User can register callbacks for visibility
@ds.on_worker_failure
def handle_failure(event: WorkerFailureEvent):
    logger.warning(f"Worker {event.worker_id} failed, recovering...")

@ds.on_recovery_complete
def handle_recovery(event: RecoveryEvent):
    logger.info(f"Recovered from failure, resuming at step {event.step}")
```

---

## Detection Mechanisms

### Heartbeat Protocol

```
Worker → Coordinator (every 5s):
  - worker_id
  - status (HEALTHY, BUSY, DRAINING)
  - current_job_id
  - resource_usage (GPU memory, utilization)

TP Peer → Peer (every 1s):
  - Lightweight ping
  - Faster detection for latency-sensitive TP groups

Coordinator → Worker (on demand):
  - Probe request
  - Used to confirm suspected failure
```

### Failure States

```
HEALTHY → SUSPECTED → FAILED
           (timeout)   (confirmed)
              ↓
         RECOVERING → HEALTHY
         (replacement)
```

---

## Checkpoint Strategy for Recovery

### Automatic Checkpointing

```python
# System behavior (not user code)
class RecoveryManager:
    def on_step_complete(self, step):
        if step % checkpoint_interval == 0:
            self.save_recovery_checkpoint()
    
    def on_failure_detected(self):
        if self.can_quick_recover():
            self.quick_recover()  # Replace worker, retry step
        else:
            self.checkpoint_recover()  # Load from checkpoint
```

### Recovery Checkpoint vs. User Checkpoint

| Type | Purpose | Frequency | Storage |
|------|---------|-----------|---------|
| **Recovery Checkpoint** | System fault tolerance | Every N steps (automatic) | Temporary, system-managed |
| **User Checkpoint** | Training resumption | User-controlled | User-specified path |

---

## What Can Kill a Job

Not all failures are recoverable:

| Situation | Outcome |
|-----------|---------|
| Single worker fails | Recovered automatically |
| Multiple workers fail, replacements available | Recovered automatically |
| Too many failures, no replacements | Job paused, waits for workers |
| Coordinator fails | Job metadata at risk (HA mitigates) |
| User code error (exception in model) | Job fails, surfaces to user |
| Persistent failure (same step fails 3x) | Job fails with error |

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **System Keeps Job Alive** | Automatic detection and recovery |
| **User Owns Training Loop** | User code unchanged, failures invisible |
| **Technical User Assumption** | Optional callbacks for visibility |

---

## Dependencies

- **Internal:**
  - Plan 03 (Communication - heartbeat transport)
  - Plan 07 (Coordinator Service - orchestration)
  - Plan 12 (Checkpoint - recovery state)
  - Plan 11 (Weights - shard loading for replacement)

---

## Testing Strategy

1. **Unit Tests:**
   - Heartbeat timeout detection
   - Failure state transitions
   - Recovery decision logic

2. **Integration Tests:**
   - Kill worker during forward_backward()
   - Kill entire PP stage
   - Kill DP replica

3. **Chaos Tests:**
   - Random worker kills
   - Network partitions
   - Cascading failures

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Fault tolerance must be validated in the Docker sandbox mesh (compose by default; swarm optional):

1. Deterministic kill scenarios mapped to the failure types above (single TP worker, entire PP stage, one DP replica).
2. Network partition scenarios using sandbox network shaping/partitioning primitives.
3. Repeatability: each scenario should be runnable locally and in CI (compose); swarm runs are reserved for “scale realism” and longer chaos suites.

---

## Success Criteria

1. Single worker failure recovers in <30 seconds
2. User training loop continues without exception
3. At most one step lost per failure
4. Correct gradient averaging with partial DP
5. Checkpoint recovery works when quick recovery fails

