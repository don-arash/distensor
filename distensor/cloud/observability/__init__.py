"""Observability for disTensor cloud.

Provides Prometheus metrics, structured logging, OpenTelemetry tracing,
and operational utilities.
"""

from distensor.cloud.observability.logging import configure_logging, get_logger
from distensor.cloud.observability.metrics import (
    MetricsMiddleware,
    get_metrics_app,
    metrics,
)
from distensor.cloud.observability.operations import OperationsService
from distensor.cloud.observability.tracing import (
    init_telemetry,
    instrument_fastapi,
    instrument_grpc_server,
    shutdown_telemetry,
)

__all__ = [
    "MetricsMiddleware",
    "OperationsService",
    "configure_logging",
    "get_logger",
    "get_metrics_app",
    "init_telemetry",
    "instrument_fastapi",
    "instrument_grpc_server",
    "metrics",
    "shutdown_telemetry",
]
