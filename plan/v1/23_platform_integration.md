# Plan 23: Platform Integration

## Overview

Implement integration points between the disTensor open-source components and the disTensor cloud platform. This includes job lifecycle callbacks, cost tracking, metrics export, and billing interfaces.

---

## Objectives

1. Implement job lifecycle callbacks for platform notifications
2. Create cost tracking and usage metering hooks
3. Add Prometheus-compatible metrics export
4. Design portal webhook integration
5. Implement billing and metering interfaces

---

## Dependencies

| Plan | What's Used |
|------|-------------|
| 19: Hub | Job submission and orchestration |
| 20: Node | Node health and compute metrics |
| 10: Results | `LossResult`, `Attribution`, `Diagnostics` |
| 12: Checkpoint | Checkpoint events for job state |

---

## Deliverables

### D23.1: Package Structure

```
distensor/
├── platform/                  # Platform integration
│   ├── __init__.py
│   ├── callbacks.py          # Job lifecycle callbacks
│   ├── metrics.py            # Prometheus metrics
│   ├── billing.py            # Usage metering
│   ├── webhooks.py           # Webhook delivery
│   └── telemetry.py          # Telemetry collection
└── hub/
    └── services/
        └── job.py            # Enhanced with callbacks
```

### D23.2: Job Lifecycle Callbacks (`platform/callbacks.py`)

```python
# distensor/platform/callbacks.py
"""Job lifecycle callbacks for platform integration."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class JobEvent(Enum):
    """Job lifecycle events."""
    
    SUBMITTED = "job.submitted"
    QUEUED = "job.queued"
    STARTED = "job.started"
    PROGRESS = "job.progress"
    CHECKPOINT_SAVED = "job.checkpoint_saved"
    PAUSED = "job.paused"
    RESUMED = "job.resumed"
    COMPLETED = "job.completed"
    FAILED = "job.failed"
    CANCELLED = "job.cancelled"


@dataclass
class JobEventData:
    """Data for a job lifecycle event.
    
    Attributes:
        job_id: Job identifier.
        event: Event type.
        timestamp: When the event occurred.
        user_id: User who owns the job.
        current_step: Current training step.
        total_steps: Total training steps.
        loss: Current loss value (if applicable).
        metadata: Additional event metadata.
    """
    
    job_id: str
    event: JobEvent
    timestamp: datetime = field(default_factory=datetime.utcnow)
    user_id: str = ""
    current_step: int = 0
    total_steps: int = 0
    loss: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "job_id": self.job_id,
            "event": self.event.value,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "loss": self.loss,
            "metadata": self.metadata,
        }


class JobCallback(ABC):
    """Abstract base class for job lifecycle callbacks."""
    
    @abstractmethod
    def on_event(self, event: JobEventData) -> None:
        """Handle a job event.
        
        Args:
            event: Job event data.
        """
        ...
    
    def on_submitted(self, event: JobEventData) -> None:
        """Called when a job is submitted."""
        self.on_event(event)
    
    def on_started(self, event: JobEventData) -> None:
        """Called when a job starts training."""
        self.on_event(event)
    
    def on_progress(self, event: JobEventData) -> None:
        """Called periodically with progress updates."""
        self.on_event(event)
    
    def on_completed(self, event: JobEventData) -> None:
        """Called when a job completes successfully."""
        self.on_event(event)
    
    def on_failed(self, event: JobEventData) -> None:
        """Called when a job fails."""
        self.on_event(event)


class LoggingCallback(JobCallback):
    """Callback that logs events."""
    
    def on_event(self, event: JobEventData) -> None:
        logger.info(
            f"Job {event.job_id}: {event.event.value} "
            f"step={event.current_step}/{event.total_steps}"
        )


class CallbackManager:
    """Manager for job lifecycle callbacks.
    
    Dispatches events to registered callbacks.
    """
    
    def __init__(self) -> None:
        self._callbacks: list[JobCallback] = []
    
    def register(self, callback: JobCallback) -> None:
        """Register a callback."""
        self._callbacks.append(callback)
    
    def unregister(self, callback: JobCallback) -> None:
        """Unregister a callback."""
        self._callbacks.remove(callback)
    
    def emit(self, event: JobEventData) -> None:
        """Emit an event to all callbacks."""
        for callback in self._callbacks:
            try:
                # Dispatch to specific handler if available
                handler = {
                    JobEvent.SUBMITTED: callback.on_submitted,
                    JobEvent.STARTED: callback.on_started,
                    JobEvent.PROGRESS: callback.on_progress,
                    JobEvent.COMPLETED: callback.on_completed,
                    JobEvent.FAILED: callback.on_failed,
                }.get(event.event, callback.on_event)
                
                handler(event)
            except Exception as e:
                logger.error(f"Callback error: {e}")
```

### D23.3: Prometheus Metrics (`platform/metrics.py`)

```python
# distensor/platform/metrics.py
"""Prometheus-compatible metrics for observability."""

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Counter:
    """A monotonically increasing counter."""
    
    name: str
    help: str
    labels: tuple[str, ...] = ()
    _values: dict[tuple, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def inc(self, amount: float = 1.0, **labels: str) -> None:
        """Increment the counter."""
        key = tuple(labels.get(l, "") for l in self.labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0) + amount
    
    def get(self, **labels: str) -> float:
        """Get current value."""
        key = tuple(labels.get(l, "") for l in self.labels)
        with self._lock:
            return self._values.get(key, 0)


@dataclass
class Gauge:
    """A gauge that can go up and down."""
    
    name: str
    help: str
    labels: tuple[str, ...] = ()
    _values: dict[tuple, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def set(self, value: float, **labels: str) -> None:
        """Set the gauge value."""
        key = tuple(labels.get(l, "") for l in self.labels)
        with self._lock:
            self._values[key] = value
    
    def inc(self, amount: float = 1.0, **labels: str) -> None:
        """Increment the gauge."""
        key = tuple(labels.get(l, "") for l in self.labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0) + amount
    
    def dec(self, amount: float = 1.0, **labels: str) -> None:
        """Decrement the gauge."""
        self.inc(-amount, **labels)


@dataclass
class Histogram:
    """A histogram for tracking distributions."""
    
    name: str
    help: str
    buckets: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
    labels: tuple[str, ...] = ()
    _values: dict[tuple, list[float]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    
    def observe(self, value: float, **labels: str) -> None:
        """Record an observation."""
        key = tuple(labels.get(l, "") for l in self.labels)
        with self._lock:
            if key not in self._values:
                self._values[key] = []
            self._values[key].append(value)


class MetricsRegistry:
    """Registry for Prometheus metrics.
    
    Example:
        registry = MetricsRegistry()
        
        jobs_submitted = registry.counter(
            "distensor_jobs_submitted_total",
            "Total number of jobs submitted",
            labels=("user_id",),
        )
        
        jobs_submitted.inc(user_id="user_123")
    """
    
    def __init__(self) -> None:
        self._metrics: dict[str, Any] = {}
    
    def counter(
        self,
        name: str,
        help: str,
        labels: tuple[str, ...] = (),
    ) -> Counter:
        """Create or get a counter."""
        if name not in self._metrics:
            self._metrics[name] = Counter(name, help, labels)
        return self._metrics[name]
    
    def gauge(
        self,
        name: str,
        help: str,
        labels: tuple[str, ...] = (),
    ) -> Gauge:
        """Create or get a gauge."""
        if name not in self._metrics:
            self._metrics[name] = Gauge(name, help, labels)
        return self._metrics[name]
    
    def histogram(
        self,
        name: str,
        help: str,
        buckets: tuple[float, ...] | None = None,
        labels: tuple[str, ...] = (),
    ) -> Histogram:
        """Create or get a histogram."""
        if name not in self._metrics:
            kwargs = {"name": name, "help": help, "labels": labels}
            if buckets is not None:
                kwargs["buckets"] = buckets
            self._metrics[name] = Histogram(**kwargs)
        return self._metrics[name]
    
    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []
        
        for metric in self._metrics.values():
            lines.append(f"# HELP {metric.name} {metric.help}")
            
            if isinstance(metric, Counter):
                lines.append(f"# TYPE {metric.name} counter")
                for labels, value in metric._values.items():
                    label_str = self._format_labels(metric.labels, labels)
                    lines.append(f"{metric.name}{label_str} {value}")
            
            elif isinstance(metric, Gauge):
                lines.append(f"# TYPE {metric.name} gauge")
                for labels, value in metric._values.items():
                    label_str = self._format_labels(metric.labels, labels)
                    lines.append(f"{metric.name}{label_str} {value}")
            
            elif isinstance(metric, Histogram):
                lines.append(f"# TYPE {metric.name} histogram")
                # Export histogram buckets
                for labels, values in metric._values.items():
                    label_str = self._format_labels(metric.labels, labels)
                    count = len(values)
                    total = sum(values)
                    
                    for bucket in metric.buckets:
                        bucket_count = sum(1 for v in values if v <= bucket)
                        lines.append(
                            f'{metric.name}_bucket{{le="{bucket}"{label_str[1:] if label_str else "}"}} {bucket_count}'
                        )
                    lines.append(f'{metric.name}_bucket{{le="+Inf"{label_str[1:] if label_str else "}"}} {count}')
                    lines.append(f"{metric.name}_sum{label_str} {total}")
                    lines.append(f"{metric.name}_count{label_str} {count}")
        
        return "\n".join(lines)
    
    def _format_labels(self, names: tuple[str, ...], values: tuple) -> str:
        """Format labels for Prometheus output."""
        if not names:
            return ""
        pairs = [f'{n}="{v}"' for n, v in zip(names, values)]
        return "{" + ",".join(pairs) + "}"


# Default metrics for hub
_hub_metrics = MetricsRegistry()

# Job metrics
jobs_submitted = _hub_metrics.counter(
    "distensor_jobs_submitted_total",
    "Total number of jobs submitted",
    labels=("user_id",),
)

jobs_completed = _hub_metrics.counter(
    "distensor_jobs_completed_total",
    "Total number of jobs completed",
    labels=("user_id", "status"),
)

jobs_active = _hub_metrics.gauge(
    "distensor_jobs_active",
    "Number of currently active jobs",
)

# Node metrics
nodes_connected = _hub_metrics.gauge(
    "distensor_nodes_connected",
    "Number of connected nodes",
    labels=("backend_type",),
)

nodes_available = _hub_metrics.gauge(
    "distensor_nodes_available",
    "Number of available nodes",
    labels=("backend_type",),
)

# Training metrics
training_steps = _hub_metrics.counter(
    "distensor_training_steps_total",
    "Total training steps executed",
    labels=("job_id",),
)

training_step_duration = _hub_metrics.histogram(
    "distensor_training_step_duration_seconds",
    "Training step duration",
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
    labels=("job_id",),
)


def get_hub_metrics() -> MetricsRegistry:
    """Get the hub metrics registry."""
    return _hub_metrics
```

### D23.4: Billing and Metering (`platform/billing.py`)

```python
# distensor/platform/billing.py
"""Usage metering and billing integration."""

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class ResourceType(Enum):
    """Types of billable resources."""
    
    COMPUTE_SECONDS = "compute_seconds"
    GPU_MEMORY_GB_HOURS = "gpu_memory_gb_hours"
    NETWORK_EGRESS_GB = "network_egress_gb"
    STORAGE_GB_HOURS = "storage_gb_hours"
    API_REQUESTS = "api_requests"


@dataclass
class UsageRecord:
    """A record of resource usage.
    
    Attributes:
        user_id: User who consumed the resource.
        job_id: Job that consumed the resource.
        resource_type: Type of resource consumed.
        quantity: Amount consumed.
        timestamp: When the usage occurred.
        metadata: Additional context.
    """
    
    user_id: str
    job_id: str
    resource_type: ResourceType
    quantity: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "job_id": self.job_id,
            "resource_type": self.resource_type.value,
            "quantity": self.quantity,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class UsageMeter:
    """Tracks resource usage for billing.
    
    Collects usage records and periodically flushes them
    to a backend (e.g., billing service).
    
    Example:
        meter = UsageMeter()
        
        # Record compute usage
        meter.record(UsageRecord(
            user_id="user_123",
            job_id="job_456",
            resource_type=ResourceType.COMPUTE_SECONDS,
            quantity=3600,  # 1 hour
        ))
        
        # Flush to billing service
        meter.flush()
    """
    
    def __init__(
        self,
        flush_interval_seconds: float = 60.0,
        max_buffer_size: int = 1000,
    ) -> None:
        """Initialize usage meter.
        
        Args:
            flush_interval_seconds: How often to auto-flush.
            max_buffer_size: Max records before forced flush.
        """
        self._buffer: list[UsageRecord] = []
        self._lock = threading.Lock()
        self._flush_interval = flush_interval_seconds
        self._max_buffer_size = max_buffer_size
        self._callbacks: list[callable] = []
        self._flush_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
    
    def record(self, record: UsageRecord) -> None:
        """Record a usage event."""
        with self._lock:
            self._buffer.append(record)
            
            if len(self._buffer) >= self._max_buffer_size:
                self._flush_locked()
    
    def record_compute(
        self,
        user_id: str,
        job_id: str,
        seconds: float,
        node_id: str = "",
        backend_type: str = "",
    ) -> None:
        """Convenience method to record compute usage."""
        self.record(UsageRecord(
            user_id=user_id,
            job_id=job_id,
            resource_type=ResourceType.COMPUTE_SECONDS,
            quantity=seconds,
            metadata={
                "node_id": node_id,
                "backend_type": backend_type,
            },
        ))
    
    def add_callback(self, callback: callable) -> None:
        """Add a flush callback.
        
        The callback receives a list of UsageRecord objects.
        """
        self._callbacks.append(callback)
    
    def flush(self) -> list[UsageRecord]:
        """Flush buffered records.
        
        Returns:
            The flushed records.
        """
        with self._lock:
            return self._flush_locked()
    
    def _flush_locked(self) -> list[UsageRecord]:
        """Flush while holding lock."""
        records = self._buffer
        self._buffer = []
        
        # Notify callbacks
        for callback in self._callbacks:
            try:
                callback(records)
            except Exception:
                pass
        
        return records
    
    def start_auto_flush(self) -> None:
        """Start background auto-flush thread."""
        if self._flush_thread is not None:
            return
        
        self._stop_event.clear()
        self._flush_thread = threading.Thread(
            target=self._auto_flush_loop,
            daemon=True,
        )
        self._flush_thread.start()
    
    def stop_auto_flush(self) -> None:
        """Stop background auto-flush thread."""
        self._stop_event.set()
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=5.0)
            self._flush_thread = None
    
    def _auto_flush_loop(self) -> None:
        """Background flush loop."""
        while not self._stop_event.is_set():
            self._stop_event.wait(self._flush_interval)
            if not self._stop_event.is_set():
                self.flush()


# Compute time tracking
class ComputeTimer:
    """Timer for tracking compute usage per job."""
    
    def __init__(self, meter: UsageMeter) -> None:
        self._meter = meter
        self._active: dict[str, dict] = {}  # job_id -> {start, user_id, node_id}
        self._lock = threading.Lock()
    
    def start(
        self,
        job_id: str,
        user_id: str,
        node_id: str = "",
        backend_type: str = "",
    ) -> None:
        """Start timing compute for a job."""
        with self._lock:
            self._active[job_id] = {
                "start": time.time(),
                "user_id": user_id,
                "node_id": node_id,
                "backend_type": backend_type,
            }
    
    def stop(self, job_id: str) -> float:
        """Stop timing and record usage.
        
        Returns:
            Elapsed seconds.
        """
        with self._lock:
            if job_id not in self._active:
                return 0.0
            
            info = self._active.pop(job_id)
            elapsed = time.time() - info["start"]
            
            self._meter.record_compute(
                user_id=info["user_id"],
                job_id=job_id,
                seconds=elapsed,
                node_id=info["node_id"],
                backend_type=info["backend_type"],
            )
            
            return elapsed
```

### D23.5: Webhook Delivery (`platform/webhooks.py`)

```python
# distensor/platform/webhooks.py
"""Webhook delivery for platform notifications."""

import hashlib
import hmac
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class WebhookConfig:
    """Configuration for webhook delivery.
    
    Attributes:
        url: Webhook endpoint URL.
        secret: Secret for HMAC signature (optional).
        timeout_seconds: Request timeout.
        max_retries: Maximum delivery attempts.
        retry_delay_seconds: Delay between retries.
    """
    
    url: str
    secret: str = ""
    timeout_seconds: float = 10.0
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@dataclass
class WebhookPayload:
    """Payload for webhook delivery."""
    
    event_type: str
    data: dict[str, Any]
    timestamp: str
    delivery_id: str


class WebhookDelivery:
    """Async webhook delivery with retries.
    
    Example:
        delivery = WebhookDelivery(WebhookConfig(
            url="https://platform.distensor.io/webhooks",
            secret="webhook_secret_123",
        ))
        
        delivery.start()
        
        # Queue a webhook
        delivery.send("job.completed", {"job_id": "123", "status": "success"})
    """
    
    def __init__(self, config: WebhookConfig) -> None:
        self._config = config
        self._queue: queue.Queue[WebhookPayload] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
    
    def start(self) -> None:
        """Start the delivery worker."""
        if self._worker_thread is not None:
            return
        
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
        )
        self._worker_thread.start()
    
    def stop(self) -> None:
        """Stop the delivery worker."""
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
    
    def send(self, event_type: str, data: dict[str, Any]) -> None:
        """Queue a webhook for delivery.
        
        Args:
            event_type: Event type (e.g., "job.completed").
            data: Event data.
        """
        import uuid
        from datetime import datetime
        
        payload = WebhookPayload(
            event_type=event_type,
            data=data,
            timestamp=datetime.utcnow().isoformat(),
            delivery_id=str(uuid.uuid4()),
        )
        self._queue.put(payload)
    
    def _worker_loop(self) -> None:
        """Background worker for delivery."""
        while not self._stop_event.is_set():
            try:
                payload = self._queue.get(timeout=1.0)
                self._deliver(payload)
            except queue.Empty:
                continue
    
    def _deliver(self, payload: WebhookPayload) -> bool:
        """Attempt to deliver a webhook."""
        body = json.dumps({
            "event_type": payload.event_type,
            "data": payload.data,
            "timestamp": payload.timestamp,
            "delivery_id": payload.delivery_id,
        })
        
        headers = {
            "Content-Type": "application/json",
            "X-DisTensor-Event": payload.event_type,
            "X-DisTensor-Delivery": payload.delivery_id,
        }
        
        # Add signature if secret configured
        if self._config.secret:
            signature = hmac.new(
                self._config.secret.encode(),
                body.encode(),
                hashlib.sha256,
            ).hexdigest()
            headers["X-DisTensor-Signature"] = f"sha256={signature}"
        
        # Attempt delivery with retries
        for attempt in range(self._config.max_retries):
            try:
                import urllib.request
                
                req = urllib.request.Request(
                    self._config.url,
                    data=body.encode(),
                    headers=headers,
                    method="POST",
                )
                
                with urllib.request.urlopen(
                    req,
                    timeout=self._config.timeout_seconds,
                ) as response:
                    if response.status < 300:
                        logger.debug(
                            f"Webhook delivered: {payload.event_type} "
                            f"({payload.delivery_id})"
                        )
                        return True
                
            except Exception as e:
                logger.warning(
                    f"Webhook delivery failed (attempt {attempt + 1}): {e}"
                )
                
                if attempt < self._config.max_retries - 1:
                    time.sleep(self._config.retry_delay_seconds * (2 ** attempt))
        
        logger.error(f"Webhook delivery failed after {self._config.max_retries} attempts")
        return False
```

### D23.6: Public API (`platform/__init__.py`)

```python
# distensor/platform/__init__.py
"""Platform integration for disTensor.

Provides integration points for the disTensor cloud platform:
- Job lifecycle callbacks
- Prometheus metrics
- Usage metering
- Webhook delivery

For self-hosted deployments, these components are optional.
"""

from distensor.platform.billing import (
    ComputeTimer,
    ResourceType,
    UsageMeter,
    UsageRecord,
)
from distensor.platform.callbacks import (
    CallbackManager,
    JobCallback,
    JobEvent,
    JobEventData,
    LoggingCallback,
)
from distensor.platform.metrics import (
    Counter,
    Gauge,
    Histogram,
    MetricsRegistry,
    get_hub_metrics,
    jobs_active,
    jobs_completed,
    jobs_submitted,
    nodes_available,
    nodes_connected,
    training_step_duration,
    training_steps,
)
from distensor.platform.webhooks import (
    WebhookConfig,
    WebhookDelivery,
    WebhookPayload,
)

__all__ = [
    # Callbacks
    "CallbackManager",
    "ComputeTimer",
    "Counter",
    "Gauge",
    "Histogram",
    "JobCallback",
    "JobEvent",
    "JobEventData",
    "LoggingCallback",
    # Metrics
    "MetricsRegistry",
    "ResourceType",
    # Billing
    "UsageMeter",
    "UsageRecord",
    # Webhooks
    "WebhookConfig",
    "WebhookDelivery",
    "WebhookPayload",
    "get_hub_metrics",
    "jobs_active",
    "jobs_completed",
    "jobs_submitted",
    "nodes_available",
    "nodes_connected",
    "training_step_duration",
    "training_steps",
]
```

---

## Integration with Hub

The hub uses these components to report events to the platform:

```python
# In hub/server.py (enhanced)

from distensor.platform import (
    CallbackManager,
    ComputeTimer,
    JobEvent,
    JobEventData,
    UsageMeter,
    WebhookConfig,
    WebhookDelivery,
    get_hub_metrics,
    jobs_active,
    jobs_submitted,
)

class Hub:
    def __init__(self, config: HubConfig) -> None:
        # ... existing init ...
        
        # Platform integration (optional)
        self._callback_manager = CallbackManager()
        self._usage_meter = UsageMeter()
        self._compute_timer = ComputeTimer(self._usage_meter)
        
        # Webhook delivery (if configured)
        self._webhook: WebhookDelivery | None = None
        if config.platform_webhook_url:
            self._webhook = WebhookDelivery(WebhookConfig(
                url=config.platform_webhook_url,
                secret=config.platform_api_key or "",
            ))
            self._webhook.start()
        
        # Connect job registry to callbacks
        self._job_registry.add_callback(self._on_job_state_change)
    
    def _on_job_state_change(
        self,
        job_id: str,
        old_state: JobState,
        new_state: JobState,
    ) -> None:
        """Handle job state changes."""
        job = self._job_registry.get(job_id)
        if job is None:
            return
        
        # Map state to event
        event_map = {
            JobState.PENDING: JobEvent.SUBMITTED,
            JobState.RUNNING: JobEvent.STARTED,
            JobState.COMPLETED: JobEvent.COMPLETED,
            JobState.FAILED: JobEvent.FAILED,
            JobState.CANCELLED: JobEvent.CANCELLED,
        }
        
        event = event_map.get(new_state)
        if event is None:
            return
        
        event_data = JobEventData(
            job_id=job_id,
            event=event,
            user_id=job.user_id,
            current_step=job.current_step,
            total_steps=job.total_steps,
        )
        
        # Emit to callbacks
        self._callback_manager.emit(event_data)
        
        # Update metrics
        if event == JobEvent.SUBMITTED:
            jobs_submitted.inc(user_id=job.user_id)
            jobs_active.inc()
        elif event in (JobEvent.COMPLETED, JobEvent.FAILED, JobEvent.CANCELLED):
            jobs_active.dec()
            jobs_completed.inc(user_id=job.user_id, status=event.value)
        
        # Send webhook
        if self._webhook is not None:
            self._webhook.send(event.value, event_data.to_dict())
```

---

## Testing Strategy

### Unit Tests

1. **Callbacks:**
   - Event emission
   - Multiple callbacks

2. **Metrics:**
   - Counter/gauge operations
   - Prometheus export format

3. **Billing:**
   - Usage recording
   - Auto-flush

4. **Webhooks:**
   - Signature generation
   - Retry logic

---

## Success Criteria

- [ ] Job lifecycle callbacks work correctly
- [ ] Metrics export in Prometheus format
- [ ] Usage metering tracks compute time
- [ ] Webhooks deliver with retries
- [ ] Hub integrates all platform components

