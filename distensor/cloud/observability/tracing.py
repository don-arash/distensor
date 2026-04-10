"""OpenTelemetry initialization for the disTensor cloud control plane.

Configures traces and metrics export to any OTLP-compatible backend
(Grafana Cloud, Jaeger, etc.). Reads standard OTel env vars:

    OTEL_EXPORTER_OTLP_ENDPOINT   — e.g. https://otlp-gateway-prod-us-west-0.grafana.net/otlp
    OTEL_EXPORTER_OTLP_HEADERS    — e.g. Authorization=Basic <base64>
    OTEL_SERVICE_NAME              — e.g. distensor-api

Call ``init_telemetry()`` once at process startup. It is safe to call
when the env vars are unset — telemetry is silently disabled.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def init_telemetry() -> bool:
    """Bootstrap OpenTelemetry providers and exporters.

    Returns:
        True if telemetry was enabled, False if skipped (no endpoint configured).
    """
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    if not endpoint:
        logger.info("OTEL_EXPORTER_OTLP_ENDPOINT not set — telemetry disabled")
        return False

    service_name = os.environ.get("OTEL_SERVICE_NAME", "distensor")

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("opentelemetry packages not installed — telemetry disabled")
        return False

    resource = Resource.create({"service.name": service_name})

    # -- Traces ---------------------------------------------------------------
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)

    logger.info("OpenTelemetry enabled — exporting to %s as %s", endpoint, service_name)
    return True


def shutdown_telemetry() -> None:
    """Flush pending spans and shut down providers."""
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if hasattr(provider, "shutdown"):
            provider.shutdown()
    except Exception:
        pass


def instrument_fastapi(app: object) -> None:
    """Add OpenTelemetry auto-instrumentation to a FastAPI app.

    Args:
        app: The FastAPI application instance.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        if not isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
            FastAPIInstrumentor.instrument_app(app)
    except ImportError:
        pass


def instrument_grpc_server(server: object) -> None:
    """Add OpenTelemetry auto-instrumentation to a gRPC server.

    Args:
        server: The gRPC server instance.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.grpc import GrpcInstrumentorServer

        if not isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
            GrpcInstrumentorServer().instrument(server=server)
    except ImportError:
        pass
