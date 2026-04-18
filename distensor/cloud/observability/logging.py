"""Structured logging for disTensor cloud.

Provides JSON-formatted logging with context propagation for:
- Request tracing (request_id, run_id, user_id)
- Security events (auth failures, revocations)
- Operational events (worker registration, run lifecycle)
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# Context variables for request tracing
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)
worker_id_var: ContextVar[str | None] = ContextVar("worker_id", default=None)


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON.

        Args:
            record: Log record.

        Returns:
            JSON-formatted log line.
        """
        log_data: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add context from context variables
        if request_id_var.get():
            log_data["request_id"] = request_id_var.get()
        if run_id_var.get():
            log_data["run_id"] = run_id_var.get()
        if user_id_var.get():
            log_data["user_id"] = user_id_var.get()
        if worker_id_var.get():
            log_data["worker_id"] = worker_id_var.get()

        # Add exception info
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        return json.dumps(log_data)


class ContextualLogger(logging.LoggerAdapter):
    """Logger adapter that includes context in all log messages."""

    def process(self, msg: str, kwargs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Process log message with context.

        Args:
            msg: Log message.
            kwargs: Keyword arguments.

        Returns:
            Processed message and kwargs.
        """
        extra = kwargs.get("extra", {})

        # Add context variables
        if request_id_var.get():
            extra["request_id"] = request_id_var.get()
        if run_id_var.get():
            extra["run_id"] = run_id_var.get()
        if user_id_var.get():
            extra["user_id"] = user_id_var.get()
        if worker_id_var.get():
            extra["worker_id"] = worker_id_var.get()

        kwargs["extra"] = extra
        return msg, kwargs


def configure_logging(
    level: str = "INFO",
    json_format: bool = True,
    include_timestamps: bool = True,
) -> None:
    """Configure logging for disTensor cloud.

    Args:
        level: Log level.
        json_format: Use JSON formatting.
        include_timestamps: Include timestamps in logs.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper()))

    if json_format:
        handler.setFormatter(StructuredFormatter())
    else:
        from distensor.core.logging import ColorFormatter, supports_color

        format_str = "%(levelname)s - %(name)s - %(message)s"
        if include_timestamps:
            format_str = "%(asctime)s - " + format_str
        handler.setFormatter(
            ColorFormatter(fmt=format_str, use_color=supports_color(sys.stdout))
        )

    root_logger.addHandler(handler)

    # Quiet noisy loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str) -> ContextualLogger:
    """Get a contextual logger.

    Args:
        name: Logger name.

    Returns:
        ContextualLogger instance.
    """
    return ContextualLogger(logging.getLogger(name), {})


def set_request_context(
    request_id: str | None = None,
    run_id: str | None = None,
    user_id: str | None = None,
    worker_id: str | None = None,
) -> None:
    """Set context for the current request.

    Args:
        request_id: Request ID.
        run_id: Run ID.
        user_id: User ID.
        worker_id: Worker ID.
    """
    if request_id:
        request_id_var.set(request_id)
    if run_id:
        run_id_var.set(run_id)
    if user_id:
        user_id_var.set(user_id)
    if worker_id:
        worker_id_var.set(worker_id)


def clear_request_context() -> None:
    """Clear the request context."""
    request_id_var.set(None)
    run_id_var.set(None)
    user_id_var.set(None)
    worker_id_var.set(None)


# Convenience functions for security logging
def log_security_event(
    event_type: str,
    details: dict[str, Any],
    level: str = "WARNING",
) -> None:
    """Log a security-relevant event.

    Args:
        event_type: Type of security event.
        details: Event details.
        level: Log level.
    """
    logger = get_logger("security")
    log_func = getattr(logger, level.lower())
    log_func(
        f"Security event: {event_type}",
        extra={"security_event": event_type, **details},
    )


def log_auth_failure(
    reason: str,
    ip_address: str | None = None,
    key_prefix: str | None = None,
) -> None:
    """Log an authentication failure.

    Args:
        reason: Failure reason.
        ip_address: Client IP address.
        key_prefix: API key prefix (for tracking).
    """
    log_security_event(
        "auth_failure",
        {
            "reason": reason,
            "ip_address": ip_address,
            "key_prefix": key_prefix,
        },
    )


def log_worker_revoked(
    node_id: str,
    reason: str,
    admin_user_id: str | None = None,
) -> None:
    """Log a worker revocation.

    Args:
        node_id: Revoked worker node ID.
        reason: Revocation reason.
        admin_user_id: Admin who performed revocation.
    """
    log_security_event(
        "worker_revoked",
        {
            "node_id": node_id,
            "reason": reason,
            "admin_user_id": admin_user_id,
        },
        level="INFO",
    )
