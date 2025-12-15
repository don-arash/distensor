"""Retry policies for gRPC operations."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import grpc

from distensor.core.exceptions import CommunicationError, RetryExhaustedError

T = TypeVar("T")

RETRYABLE_CODES = frozenset(
    {
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.StatusCode.DEADLINE_EXCEEDED,
    }
)

NON_RETRYABLE_CODES = frozenset(
    {
        grpc.StatusCode.INVALID_ARGUMENT,
        grpc.StatusCode.NOT_FOUND,
        grpc.StatusCode.PERMISSION_DENIED,
        grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.UNAUTHENTICATED,
    }
)


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for retry behavior."""

    max_retries: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 30.0
    exponential_base: float = 2.0
    jitter: bool = True


def is_retryable(code: grpc.StatusCode) -> bool:
    """Check if a gRPC status code is retryable."""
    return code in RETRYABLE_CODES


def calculate_backoff(attempt: int, config: RetryConfig) -> float:
    """Calculate backoff delay for a given attempt."""
    delay = config.base_delay_seconds * (config.exponential_base**attempt)
    delay = min(delay, config.max_delay_seconds)
    if config.jitter:
        delay = delay * (0.5 + random.random())
    return delay


def retry_call(
    func: Callable[[], T],
    config: RetryConfig | None = None,
    idempotent: bool = True,
) -> T:
    """Execute a gRPC call with retry logic.

    Args:
        func: Callable that makes the gRPC call
        config: Retry configuration (uses defaults if None)
        idempotent: If False, only retry on UNAVAILABLE before first response

    Returns:
        Result from successful call

    Raises:
        RetryExhaustedError: All retry attempts failed
        CommunicationError: Non-retryable error occurred
    """
    config = config or RetryConfig()
    last_error: grpc.RpcError | None = None

    for attempt in range(config.max_retries + 1):
        try:
            return func()
        except grpc.RpcError as e:
            last_error = e
            code = e.code()

            if code in NON_RETRYABLE_CODES:
                raise CommunicationError(
                    f"gRPC error: {code.name}",
                    {"code": code.name, "details": e.details()},
                ) from e

            if not idempotent and code == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise CommunicationError(
                    "Non-idempotent operation timed out",
                    {"code": code.name, "details": e.details()},
                ) from e

            if not is_retryable(code):
                raise CommunicationError(
                    f"gRPC error: {code.name}",
                    {"code": code.name, "details": e.details()},
                ) from e

            if attempt < config.max_retries:
                delay = calculate_backoff(attempt, config)
                time.sleep(delay)

    raise RetryExhaustedError(
        f"All {config.max_retries + 1} attempts failed",
        {
            "last_code": last_error.code().name if last_error else "unknown",
            "last_details": last_error.details() if last_error else None,
        },
    )
