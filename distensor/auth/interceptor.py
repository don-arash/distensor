"""gRPC authentication interceptors."""

from collections.abc import Callable
from typing import Any

import grpc

from distensor.auth.api_key import APIKey, load_api_key
from distensor.core.exceptions import AuthenticationError

AUTH_METADATA_KEY = "x-distensor-api-key"
SESSION_METADATA_KEY = "x-distensor-session-id"

# Key validator: returns (is_valid, user_id, provider_id).
KeyValidator = Callable[[str], tuple[bool, str | None, str | None]]


class HubAuthContext:
    """Auth principal exposed to hub servicers via ``context.auth``.

    Mirrors the shape of ``distensor.cloud.grpc.interceptor.AuthContext`` so
    hub services can read ``context.auth.provider_id`` / ``context.auth.user_id``
    uniformly regardless of which interceptor populated it.
    """

    __slots__ = ("provider_id", "user_id")

    def __init__(self, user_id: str | None = None, provider_id: str | None = None) -> None:
        self.user_id = user_id
        self.provider_id = provider_id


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

    def _default_validator(self, key: str) -> tuple[bool, str | None, str | None]:
        """Format-only validator used when no cloud-backed validator is supplied.

        Returns (valid, user_id, provider_id). Standalone mode can't resolve
        the key's owner, so identity fields are None and servicers treat the
        call as unattributed.
        """
        try:
            APIKey.parse(key)
            return True, None, None
        except AuthenticationError:
            return False, None, None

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

        valid, user_id, provider_id = self._validator(api_key)
        if not valid:
            return _create_unauthenticated_handler("Invalid API key")

        # Wrap the downstream handler so servicers see the authenticated
        # principal on ``context.auth``. Without this, provider attribution
        # on worker registration silently defaults to "(default)".
        handler = continuation(handler_call_details)
        if handler is None:
            return None
        auth = HubAuthContext(user_id=user_id, provider_id=provider_id)
        return _wrap_handler_with_auth(handler, auth)


def _wrap_handler_with_auth(
    handler: grpc.RpcMethodHandler,
    auth: HubAuthContext,
) -> grpc.RpcMethodHandler:
    """Return a handler that attaches ``auth`` to ``context.auth`` before dispatch."""

    def _unary(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(request: Any, context: grpc.ServicerContext) -> Any:
            context.auth = auth  # type: ignore[attr-defined]
            return fn(request, context)

        return wrapped

    def _stream(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(request_iterator: Any, context: grpc.ServicerContext) -> Any:
            context.auth = auth  # type: ignore[attr-defined]
            return fn(request_iterator, context)

        return wrapped

    if handler.unary_unary:
        return grpc.unary_unary_rpc_method_handler(
            _unary(handler.unary_unary),
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
    if handler.unary_stream:
        return grpc.unary_stream_rpc_method_handler(
            _unary(handler.unary_stream),
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
    if handler.stream_unary:
        return grpc.stream_unary_rpc_method_handler(
            _stream(handler.stream_unary),
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
    if handler.stream_stream:
        return grpc.stream_stream_rpc_method_handler(
            _stream(handler.stream_stream),
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
    return handler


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
