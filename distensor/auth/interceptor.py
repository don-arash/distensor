"""gRPC authentication interceptors."""

from collections.abc import Callable
from typing import Any

import grpc

from distensor.auth.api_key import APIKey, load_api_key
from distensor.core.exceptions import AuthenticationError

AUTH_METADATA_KEY = "x-distensor-api-key"
SESSION_METADATA_KEY = "x-distensor-session-id"

# Type alias for key validator function: returns (is_valid, user_id)
KeyValidator = Callable[[str], tuple[bool, str | None]]


class ClientAuthInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Client-side interceptor that adds API key to unary requests."""

    def __init__(self, api_key: APIKey | None = None) -> None:
        """Initialize the interceptor.

        Args:
            api_key: API key to use. If None, loads from env/file.
        """
        self._api_key = api_key or load_api_key()

    def intercept_unary_unary(
        self,
        continuation: Callable[..., Any],
        client_call_details: grpc.ClientCallDetails,
        request: Any,
    ) -> Any:
        """Add auth metadata to outgoing unary request."""
        if not self._api_key:
            return continuation(client_call_details, request)

        metadata = list(client_call_details.metadata or [])
        metadata.append((AUTH_METADATA_KEY, self._api_key.value))

        new_details = _ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )

        return continuation(new_details, request)


class ClientStreamUnaryInterceptor(grpc.StreamUnaryClientInterceptor):
    """Client-side interceptor for stream-unary calls."""

    def __init__(self, api_key: APIKey | None = None) -> None:
        """Initialize the interceptor.

        Args:
            api_key: API key to use. If None, loads from env/file.
        """
        self._api_key = api_key or load_api_key()

    def intercept_stream_unary(
        self,
        continuation: Callable[..., Any],
        client_call_details: grpc.ClientCallDetails,
        request_iterator: Any,
    ) -> Any:
        """Add auth metadata to streaming request."""
        if not self._api_key:
            return continuation(client_call_details, request_iterator)

        metadata = list(client_call_details.metadata or [])
        metadata.append((AUTH_METADATA_KEY, self._api_key.value))

        new_details = _ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )

        return continuation(new_details, request_iterator)


class ClientUnaryStreamInterceptor(grpc.UnaryStreamClientInterceptor):
    """Client-side interceptor for unary-stream calls."""

    def __init__(self, api_key: APIKey | None = None) -> None:
        """Initialize the interceptor.

        Args:
            api_key: API key to use. If None, loads from env/file.
        """
        self._api_key = api_key or load_api_key()

    def intercept_unary_stream(
        self,
        continuation: Callable[..., Any],
        client_call_details: grpc.ClientCallDetails,
        request: Any,
    ) -> Any:
        """Add auth metadata to outgoing unary-stream request."""
        if not self._api_key:
            return continuation(client_call_details, request)

        metadata = list(client_call_details.metadata or [])
        metadata.append((AUTH_METADATA_KEY, self._api_key.value))

        new_details = _ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )

        return continuation(new_details, request)


class ClientStreamStreamInterceptor(grpc.StreamStreamClientInterceptor):
    """Client-side interceptor for bidirectional streaming calls."""

    def __init__(self, api_key: APIKey | None = None) -> None:
        """Initialize the interceptor.

        Args:
            api_key: API key to use. If None, loads from env/file.
        """
        self._api_key = api_key or load_api_key()

    def intercept_stream_stream(
        self,
        continuation: Callable[..., Any],
        client_call_details: grpc.ClientCallDetails,
        request_iterator: Any,
    ) -> Any:
        """Add auth metadata to bidirectional streaming request."""
        if not self._api_key:
            return continuation(client_call_details, request_iterator)

        metadata = list(client_call_details.metadata or [])
        metadata.append((AUTH_METADATA_KEY, self._api_key.value))

        new_details = _ClientCallDetails(
            method=client_call_details.method,
            timeout=client_call_details.timeout,
            metadata=metadata,
            credentials=client_call_details.credentials,
            wait_for_ready=client_call_details.wait_for_ready,
            compression=client_call_details.compression,
        )

        return continuation(new_details, request_iterator)


class _ClientCallDetails(
    grpc.ClientCallDetails,
):
    """Implementation of ClientCallDetails for modified metadata."""

    def __init__(
        self,
        method: str,
        timeout: float | None,
        metadata: list[tuple[str, str]] | None,
        credentials: grpc.CallCredentials | None,
        wait_for_ready: bool | None,
        compression: grpc.Compression | None,
    ) -> None:
        self._method = method
        self._timeout = timeout
        self._metadata = metadata
        self._credentials = credentials
        self._wait_for_ready = wait_for_ready
        self._compression = compression

    @property
    def method(self) -> str:
        return self._method

    @property
    def timeout(self) -> float | None:
        return self._timeout

    @property
    def metadata(self) -> list[tuple[str, str]] | None:
        return self._metadata

    @property
    def credentials(self) -> grpc.CallCredentials | None:
        return self._credentials

    @property
    def wait_for_ready(self) -> bool | None:
        return self._wait_for_ready

    @property
    def compression(self) -> grpc.Compression | None:
        return self._compression


class HubAuthInterceptor(grpc.ServerInterceptor):
    """Hub-side interceptor that validates API keys.

    Can be configured with different validators:
    - Local mode: Accept any key with valid format
    - Cloud mode: Validate against auth service
    """

    def __init__(
        self,
        validator: KeyValidator | None = None,
        skip_methods: set[str] | None = None,
    ) -> None:
        """Initialize hub auth interceptor.

        Args:
            validator: Function that validates API key, returns (valid, user_id).
                      If None, accepts any validly-formatted key.
            skip_methods: Set of method names to skip auth (e.g., health checks).
        """
        self._validator = validator or self._default_validator
        self._skip_methods = skip_methods or {
            "/grpc.health.v1.Health/Check",
            "/grpc.health.v1.Health/Watch",
            "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        }

    def _default_validator(self, key: str) -> tuple[bool, str | None]:
        """Default validator: accept any validly-formatted key."""
        try:
            parsed = APIKey.parse(key)
            return True, f"user_{parsed.key_type}"
        except AuthenticationError:
            return False, None

    def intercept_service(
        self,
        continuation: Callable[..., grpc.RpcMethodHandler],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        """Intercept and validate incoming requests."""
        method = handler_call_details.method

        # Skip auth for certain methods
        if method in self._skip_methods:
            return continuation(handler_call_details)

        # Extract API key from metadata
        metadata = dict(handler_call_details.invocation_metadata or [])
        api_key = metadata.get(AUTH_METADATA_KEY)

        if not api_key:
            return _create_unauthenticated_handler("Missing API key")

        # Validate key
        valid, _user_id = self._validator(api_key)
        if not valid:
            return _create_unauthenticated_handler("Invalid API key")

        # Key is valid, continue to handler
        return continuation(handler_call_details)


def _create_unauthenticated_handler(message: str) -> grpc.RpcMethodHandler:
    """Create a handler that rejects with UNAUTHENTICATED status."""

    def abort_unary_unary(
        _request: Any,
        context: grpc.ServicerContext,
    ) -> None:
        context.abort(grpc.StatusCode.UNAUTHENTICATED, message)

    return grpc.unary_unary_rpc_method_handler(abort_unary_unary)


def create_auth_interceptors(api_key: APIKey | None = None) -> list[Any]:
    """Create client-side auth interceptors for all call types.

    Args:
        api_key: API key to use. If None, loads from env/file.

    Returns:
        List of gRPC interceptors to add to channel.
    """
    return [
        ClientAuthInterceptor(api_key),
        ClientStreamUnaryInterceptor(api_key),
        ClientUnaryStreamInterceptor(api_key),
        ClientStreamStreamInterceptor(api_key),
    ]
