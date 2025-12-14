"""Session management for disTensor."""

import threading
from typing import Any

from distensor.core.exceptions import SessionError
from distensor.core.modes import Mode, ModeBackend, get_backend_for_mode

_session: "Session | None" = None
_session_lock = threading.Lock()


class Session:
    """Global session managing disTensor state."""

    def __init__(
        self,
        mode: Mode,
        api_key: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize session with execution mode and optional configuration.

        Args:
            mode: Execution mode (local, local_distributed, etc.)
            api_key: API key for cloud modes
            seed: Random seed for reproducibility

        Raises:
            SessionError: If API key is required but not provided
        """
        self.mode = mode
        self.api_key = api_key
        self.seed = seed
        self.backend: ModeBackend = get_backend_for_mode(mode)

        if self.backend.requires_api_key() and api_key is None:
            raise SessionError(
                f"API key required for mode {mode.value}",
                {"mode": mode.value},
            )

        self.backend.initialize(self)

    def shutdown(self) -> None:
        """Shutdown session and clean up resources."""
        self.backend.shutdown()

    def to_dict(self) -> dict[str, Any]:
        """Serialize session state to dict."""
        return {
            "mode": self.mode.value,
            "seed": self.seed,
            "is_cloud": self.backend.is_cloud(),
        }


def init(
    mode: str | Mode,
    api_key: str | None = None,
    seed: int | None = None,
) -> Session:
    """Initialize the global disTensor session.

    Args:
        mode: Execution mode (local, local_distributed, local_workers, sandbox, production)
        api_key: API key for cloud modes (sandbox, production)
        seed: Random seed for reproducibility

    Returns:
        Initialized Session instance

    Raises:
        SessionError: If session is already initialized or configuration is invalid

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="local")
        >>> session = ds.get_session()
    """
    global _session

    with _session_lock:
        if _session is not None:
            raise SessionError(
                "Session already initialized. Call ds.reset() first to reinitialize.",
                {"current_mode": _session.mode.value},
            )

        mode_enum = Mode(mode) if isinstance(mode, str) else mode
        _session = Session(mode=mode_enum, api_key=api_key, seed=seed)
        return _session


def is_initialized() -> bool:
    """Check if the session is initialized.

    Returns:
        True if session is initialized, False otherwise

    Example:
        >>> import distensor as ds
        >>> ds.is_initialized()
        False
        >>> ds.init(mode="local")
        >>> ds.is_initialized()
        True
    """
    return _session is not None


def get_session() -> Session:
    """Get the current session.

    Returns:
        Current Session instance

    Raises:
        SessionError: If session is not initialized

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="local")
        >>> session = ds.get_session()
        >>> print(session.mode)
        Mode.LOCAL
    """
    if _session is None:
        raise SessionError(
            "Session not initialized. Call ds.init() first.",
            {"initialized": False},
        )
    return _session


def reset() -> None:
    """Reset the session (primarily for testing).

    This shuts down the current session and allows re-initialization.

    Example:
        >>> import distensor as ds
        >>> ds.init(mode="local")
        >>> ds.reset()
        >>> ds.init(mode="local_distributed")
    """
    global _session

    with _session_lock:
        if _session is not None:
            _session.shutdown()
            _session = None
