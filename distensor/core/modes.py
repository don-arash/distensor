"""Execution modes and backends for disTensor."""

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from distensor.core.session import Session


class Mode(str, Enum):
    """Execution modes for progressive development."""

    LOCAL = "local"
    LOCAL_DISTRIBUTED = "local_distributed"
    LOCAL_WORKERS = "local_workers"
    SANDBOX = "sandbox"
    PRODUCTION = "production"


class ModeBackend(ABC):
    """Abstract base class for mode-specific backends."""

    @abstractmethod
    def initialize(self, session: "Session") -> None:
        """Initialize backend with session context."""

    @abstractmethod
    def shutdown(self) -> None:
        """Clean up backend resources."""

    @abstractmethod
    def is_cloud(self) -> bool:
        """Check if this backend uses cloud infrastructure."""

    @abstractmethod
    def requires_api_key(self) -> bool:
        """Check if this backend requires an API key."""


class LocalBackend(ModeBackend):
    """Single process, simulated backend."""

    def initialize(self, session: "Session") -> None:
        """Initialize local backend."""

    def shutdown(self) -> None:
        """No cleanup needed for local mode."""

    def is_cloud(self) -> bool:
        """Local mode is not cloud-based."""
        return False

    def requires_api_key(self) -> bool:
        """Local mode does not require API key."""
        return False


class LocalDistributedBackend(ModeBackend):
    """Multi-process, real communication backend."""

    def initialize(self, session: "Session") -> None:
        """Initialize local distributed backend."""

    def shutdown(self) -> None:
        """Clean up local distributed resources."""

    def is_cloud(self) -> bool:
        """Local distributed mode is not cloud-based."""
        return False

    def requires_api_key(self) -> bool:
        """Local distributed mode does not require API key."""
        return False


class LocalWorkersBackend(ModeBackend):
    """Real worker daemons locally backend."""

    def initialize(self, session: "Session") -> None:
        """Initialize local workers backend."""

    def shutdown(self) -> None:
        """Clean up local worker daemons."""

    def is_cloud(self) -> bool:
        """Local workers mode is not cloud-based."""
        return False

    def requires_api_key(self) -> bool:
        """Local workers mode does not require API key."""
        return False


class SandboxBackend(ModeBackend):
    """Cloud infrastructure, limited scale backend."""

    def initialize(self, session: "Session") -> None:
        """Initialize sandbox backend."""

    def shutdown(self) -> None:
        """Clean up sandbox resources."""

    def is_cloud(self) -> bool:
        """Sandbox mode is cloud-based."""
        return True

    def requires_api_key(self) -> bool:
        """Sandbox mode requires API key."""
        return True


class ProductionBackend(ModeBackend):
    """Full cloud infrastructure backend."""

    def initialize(self, session: "Session") -> None:
        """Initialize production backend."""

    def shutdown(self) -> None:
        """Clean up production resources."""

    def is_cloud(self) -> bool:
        """Production mode is cloud-based."""
        return True

    def requires_api_key(self) -> bool:
        """Production mode requires API key."""
        return True


def get_backend_for_mode(mode: Mode) -> ModeBackend:
    """Get the appropriate backend for a given mode."""
    backends: dict[Mode, type[ModeBackend]] = {
        Mode.LOCAL: LocalBackend,
        Mode.LOCAL_DISTRIBUTED: LocalDistributedBackend,
        Mode.LOCAL_WORKERS: LocalWorkersBackend,
        Mode.SANDBOX: SandboxBackend,
        Mode.PRODUCTION: ProductionBackend,
    }
    return backends[mode]()
