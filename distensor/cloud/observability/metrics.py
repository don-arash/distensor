"""Prometheus metrics for disTensor cloud.

Provides metrics for:
- HTTP request rates, latency, errors
- gRPC request rates, latency, errors
- Allocation success/failure rates
- Worker health and churn
- Run lifecycle durations
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi import FastAPI
    from starlette.requests import Request


class CloudMetrics:
    """Prometheus metrics for disTensor cloud services."""

    def __init__(self) -> None:
        """Initialize metrics."""
        # HTTP metrics
        self.http_requests_total = Counter(
            "distensor_http_requests_total",
            "Total HTTP requests",
            ["method", "endpoint", "status"],
        )
        self.http_request_duration_seconds = Histogram(
            "distensor_http_request_duration_seconds",
            "HTTP request duration in seconds",
            ["method", "endpoint"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        )

        # gRPC metrics
        self.grpc_requests_total = Counter(
            "distensor_grpc_requests_total",
            "Total gRPC requests",
            ["method", "status"],
        )
        self.grpc_request_duration_seconds = Histogram(
            "distensor_grpc_request_duration_seconds",
            "gRPC request duration in seconds",
            ["method"],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
        )

        # Allocation metrics
        self.allocations_requested = Counter(
            "distensor_allocations_requested_total",
            "Total allocation requests",
            ["status"],
        )
        self.allocations_active = Gauge(
            "distensor_allocations_active",
            "Currently active allocations",
        )
        self.allocation_duration_seconds = Histogram(
            "distensor_allocation_duration_seconds",
            "Time to allocate workers in seconds",
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        )

        # Worker metrics
        self.workers_total = Gauge(
            "distensor_workers_total",
            "Total registered workers",
            ["compute_backend", "region"],
        )
        self.workers_available = Gauge(
            "distensor_workers_available",
            "Available workers",
        )
        self.worker_heartbeat_failures = Counter(
            "distensor_worker_heartbeat_failures_total",
            "Worker heartbeat failures",
        )
        self.workers_pruned = Counter(
            "distensor_workers_pruned_total",
            "Workers pruned due to staleness",
        )
        self.register_persistence_failures = Counter(
            "distensor_hub_register_persistence_failures_total",
            "HybridNodeRegistry.register() failures by backend (see GitHub #33)",
            ["backend"],
        )

        # Run metrics
        self.runs_total = Counter(
            "distensor_runs_total",
            "Total training runs",
            ["status"],
        )
        self.runs_active = Gauge(
            "distensor_runs_active",
            "Currently active runs",
        )
        self.run_duration_seconds = Histogram(
            "distensor_run_duration_seconds",
            "Run duration in seconds",
            ["status"],
            buckets=[60, 300, 600, 1800, 3600, 7200, 14400, 28800],
        )

        # Auth metrics
        self.auth_attempts = Counter(
            "distensor_auth_attempts_total",
            "Authentication attempts",
            ["result"],
        )
        self.api_keys_active = Gauge(
            "distensor_api_keys_active",
            "Active API keys",
        )

        # Usage/Billing metrics
        self.ledger_events = Counter(
            "distensor_ledger_events_total",
            "Ledger events recorded",
            ["event_type"],
        )

    def record_http_request(
        self,
        method: str,
        endpoint: str,
        status: int,
        duration: float,
    ) -> None:
        """Record an HTTP request.

        Args:
            method: HTTP method.
            endpoint: Request endpoint.
            status: Response status code.
            duration: Request duration in seconds.
        """
        self.http_requests_total.labels(method=method, endpoint=endpoint, status=str(status)).inc()
        self.http_request_duration_seconds.labels(method=method, endpoint=endpoint).observe(
            duration
        )

    def record_grpc_request(
        self,
        method: str,
        status: str,
        duration: float,
    ) -> None:
        """Record a gRPC request.

        Args:
            method: gRPC method name.
            status: Status code.
            duration: Request duration in seconds.
        """
        self.grpc_requests_total.labels(method=method, status=status).inc()
        self.grpc_request_duration_seconds.labels(method=method).observe(duration)

    def record_allocation(self, success: bool, duration: float) -> None:
        """Record an allocation attempt.

        Args:
            success: Whether allocation succeeded.
            duration: Time to allocate.
        """
        self.allocations_requested.labels(status="success" if success else "failure").inc()
        if success:
            self.allocation_duration_seconds.observe(duration)

    def record_run_completed(self, status: str, duration: float) -> None:
        """Record a completed run.

        Args:
            status: Final run status.
            duration: Run duration.
        """
        self.runs_total.labels(status=status).inc()
        self.run_duration_seconds.labels(status=status).observe(duration)

    def record_auth_attempt(self, success: bool) -> None:
        """Record an authentication attempt.

        Args:
            success: Whether authentication succeeded.
        """
        self.auth_attempts.labels(result="success" if success else "failure").inc()


# Global metrics instance
metrics = CloudMetrics()


class MetricsMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware for automatic request metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and record metrics.

        Args:
            request: HTTP request.
            call_next: Next middleware.

        Returns:
            HTTP response.
        """
        start_time = time.time()

        response = await call_next(request)

        duration = time.time() - start_time

        # Extract endpoint pattern (remove path params)
        endpoint = request.url.path

        metrics.record_http_request(
            method=request.method,
            endpoint=endpoint,
            status=response.status_code,
            duration=duration,
        )

        return response


def get_metrics_app() -> FastAPI:
    """Create a FastAPI app for serving metrics.

    Returns:
        FastAPI app with /metrics endpoint.
    """
    from fastapi import FastAPI

    app = FastAPI(title="disTensor Metrics", docs_url=None, redoc_url=None)

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        """Prometheus metrics endpoint."""
        return Response(
            content=generate_latest(),
            media_type="text/plain; version=0.0.4",
        )

    return app
