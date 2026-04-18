"""Exception hierarchy for disTensor."""

from typing import Any


class DisTensorError(Exception):
    """Base exception for all disTensor errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize exception to dict for transport."""
        return {
            "type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(DisTensorError):
    """Invalid configuration provided."""


class SessionError(DisTensorError):
    """Session-related errors (not initialized, already initialized)."""


class MeshError(DisTensorError):
    """Mesh query or discovery failures."""


class JobError(DisTensorError):
    """Job submission or execution failures."""


class JobNotFoundError(JobError):
    """Raised when an operation references a job_id that is not in the registry."""


class CommunicationError(DisTensorError):
    """Network or transport failures."""


class CheckpointError(DisTensorError):
    """Checkpoint save or load failures."""


class ValidationError(DisTensorError):
    """Input validation failures."""


class InvalidStateError(DisTensorError):
    """Operation called on an object that is in an invalid state for it.

    Example: ``DistributedModel.forward_backward`` invoked on a meta-device
    model that has not been materialized with real weights.
    """


class InvalidTopologyError(DisTensorError):
    """Topology configuration is inconsistent.

    Raised when the parallelism degrees supplied to a rank decomposition
    disagree with the number of workers (e.g. ``dp*tp*pp*sp != worker_count``),
    when an index falls outside ``[0, dp*tp*pp*sp)``, or when any degree is
    non-positive. See ADR-0007 and ``distensor.core.topology``.
    """


class RetryExhaustedError(CommunicationError):
    """All retry attempts exhausted."""


class SecurityError(DisTensorError):
    """TLS or credential failures."""


class TraceabilityError(DisTensorError):
    """Model tracing failed - not FX-traceable."""


class CollectiveError(CommunicationError):
    """Collective operation failure."""


class TrainingError(DisTensorError):
    """Training execution error (NaN gradients, sync failures, etc.)."""


class DataError(DisTensorError):
    """Data loading or processing failures."""


class ProfilingError(DisTensorError):
    """Profiling execution or analysis failures."""


class RegistryPersistenceError(DisTensorError):
    """A registry persistence backend (Redis, Postgres) failed during a write.

    Raised by ``HybridNodeRegistry`` when a Redis or Postgres write fails.
    The ``backend`` detail identifies which store failed so callers (notably
    ``MeshService``) can translate it into a structured gRPC ``UNAVAILABLE``
    response instead of letting the underlying driver exception propagate as
    ``UNKNOWN``. See GitHub issue #33.
    """

    def __init__(self, message: str, backend: str) -> None:
        super().__init__(message, {"backend": backend})
        self.backend = backend


class AuthenticationError(DisTensorError):
    """Authentication failed (invalid or missing credentials)."""


class AuthorizationError(DisTensorError):
    """User lacks required permissions for the operation."""


class RateLimitError(DisTensorError):
    """Rate limit exceeded.

    Attributes:
        retry_after_seconds: Seconds to wait before retrying, if known.
    """

    def __init__(
        self,
        message: str,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(message, {"retry_after_seconds": retry_after_seconds})
        self.retry_after_seconds = retry_after_seconds
