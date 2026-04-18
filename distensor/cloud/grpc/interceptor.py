"""gRPC interceptors for authentication and metering.

These interceptors add authentication and usage tracking to gRPC services
in production cloud deployments.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import grpc

if TYPE_CHECKING:
    from collections.abc import Callable

    from distensor.cloud.services.accounting import AccountingService
    from distensor.cloud.services.auth import AuthService

logger = logging.getLogger(__name__)


# Metadata keys
AUTH_METADATA_KEY = "authorization"
API_KEY_METADATA_KEY = "x-api-key"
RUN_CREDENTIAL_METADATA_KEY = "x-run-credential"
USER_ID_CONTEXT_KEY = "user_id"
PROVIDER_ID_CONTEXT_KEY = "provider_id"
SCOPES_CONTEXT_KEY = "scopes"


class AuthContext:
    """Authentication context for a gRPC call."""

    def __init__(
        self,
        user_id: str | None = None,
        provider_id: str | None = None,
        scopes: list[str] | None = None,
    ) -> None:
        """Initialize auth context.

        Args:
            user_id: Authenticated user ID.
            provider_id: Authenticated provider ID.
            scopes: Permission scopes.
        """
        self.user_id = user_id
        self.provider_id = provider_id
        self.scopes = scopes or []

    @property
    def is_authenticated(self) -> bool:
        """Check if authenticated."""
        return self.user_id is not None or self.provider_id is not None

    def has_scope(self, scope: str) -> bool:
        """Check if context has a specific scope."""
        return scope in self.scopes


class AuthInterceptor(grpc.ServerInterceptor):
    """gRPC server interceptor for authentication.

    Validates API keys and run credentials on incoming gRPC calls.
    Injects user/provider ID into the context for service use.
    """

    def __init__(
        self,
        auth_service: AuthService,
        skip_methods: list[str] | None = None,
    ) -> None:
        """Initialize the auth interceptor.

        Args:
            auth_service: Auth service for validation.
            skip_methods: Method names to skip authentication.
        """
        self._auth_service = auth_service
        self._skip_methods = set(skip_methods or [])

    def intercept_service(
        self,
        continuation: Callable,
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler:
        """Intercept the gRPC call for authentication.

        Args:
            continuation: Next handler in the chain.
            handler_call_details: Call details including metadata.

        Returns:
            RPC method handler.
        """
        method = handler_call_details.method

        # Skip authentication for certain methods
        if self._should_skip(method):
            return continuation(handler_call_details)

        # Create authenticated handler wrapper
        return self._create_authenticated_handler(
            continuation(handler_call_details),
            handler_call_details,
        )

    def _should_skip(self, method: str) -> bool:
        """Check if method should skip authentication.

        Args:
            method: Full method name.

        Returns:
            True if should skip.
        """
        # Extract method name from full path (e.g., /package.Service/Method)
        method_name = method.split("/")[-1] if "/" in method else method
        return method_name in self._skip_methods

    def _create_authenticated_handler(
        self,
        handler: grpc.RpcMethodHandler | None,
        call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        """Create an authenticated wrapper for the handler.

        Args:
            handler: Original handler.
            call_details: Call details.

        Returns:
            Wrapped handler.
        """
        if handler is None:
            return None

        # Get metadata
        metadata = dict(call_details.invocation_metadata or [])

        # Extract credentials
        auth_context = self._authenticate(metadata)

        # Create wrapper based on handler type
        if handler.unary_unary:
            return grpc.unary_unary_rpc_method_handler(
                self._wrap_unary(handler.unary_unary, auth_context),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        elif handler.unary_stream:
            return grpc.unary_stream_rpc_method_handler(
                self._wrap_unary(handler.unary_stream, auth_context),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        elif handler.stream_unary:
            return grpc.stream_unary_rpc_method_handler(
                self._wrap_stream(handler.stream_unary, auth_context),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        elif handler.stream_stream:
            return grpc.stream_stream_rpc_method_handler(
                self._wrap_stream(handler.stream_stream, auth_context),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        return handler

    def _authenticate(self, metadata: dict[str, str]) -> AuthContext:
        """Authenticate from metadata.

        Args:
            metadata: Call metadata.

        Returns:
            AuthContext.
        """
        # Try API key
        api_key = metadata.get(API_KEY_METADATA_KEY)
        if not api_key:
            # Try Authorization header
            auth_header = metadata.get(AUTH_METADATA_KEY, "")
            if auth_header.startswith("Bearer "):
                api_key = auth_header[7:]

        if api_key:
            result = self._auth_service.validate_api_key(api_key)
            if result.success:
                return AuthContext(
                    user_id=result.user_id,
                    provider_id=result.provider_id,
                    scopes=result.scopes,
                )

        # Try run credential
        run_credential = metadata.get(RUN_CREDENTIAL_METADATA_KEY)
        if run_credential:
            result = self._auth_service.validate_run_credential(run_credential)
            if result.success:
                return AuthContext(
                    user_id=result.user_id,
                    scopes=result.scopes,
                )

        return AuthContext()

    def _wrap_unary(
        self,
        handler: Callable,
        auth_context: AuthContext,
    ) -> Callable:
        """Wrap a unary handler with auth context.

        Args:
            handler: Original handler.
            auth_context: Auth context.

        Returns:
            Wrapped handler.
        """

        def wrapped(request: Any, context: grpc.ServicerContext) -> Any:
            """Inject auth context and invoke the handler."""
            # Inject auth context into servicer context
            context.auth = auth_context  # type: ignore
            return handler(request, context)

        return wrapped

    def _wrap_stream(
        self,
        handler: Callable,
        auth_context: AuthContext,
    ) -> Callable:
        """Wrap a stream handler with auth context.

        Args:
            handler: Original handler.
            auth_context: Auth context.

        Returns:
            Wrapped handler.
        """

        def wrapped(request_iterator: Any, context: grpc.ServicerContext) -> Any:
            """Inject auth context and invoke the streaming handler."""
            context.auth = auth_context  # type: ignore
            return handler(request_iterator, context)

        return wrapped


class MeteringInterceptor(grpc.ServerInterceptor):
    """gRPC server interceptor for usage metering — NOT WIRED.

    **Status:** this interceptor is defined and exported but never
    installed on any gRPC server in the current codebase. Its per-RPC
    hook (``_record_usage``) previously debug-logged and discarded every
    call, producing an invisible billing gap. To prevent anyone enabling
    it in its current shape, ``_record_usage`` now raises
    ``NotImplementedError``.

    **Design gap (audit item #19):** ``AccountingService.record_usage_event``
    requires a ``UsageEvent(run_id, worker_id, ...)``. Most gRPC
    interceptor-visible calls (heartbeat, register, generic worker RPCs)
    have no ``run_id`` in scope — attribution only makes sense for
    training-scoped calls. Real per-RPC metering therefore needs a
    product decision about which RPCs are billable and how ``run_id``
    flows into their auth context. The HTTP endpoint
    ``/api/v1/usage/event`` already exists for explicit training-progress
    metering and is the working path today.
    """

    def __init__(
        self,
        accounting_service: AccountingService,
        billable_methods: list[str] | None = None,
    ) -> None:
        """Initialize the metering interceptor.

        Args:
            accounting_service: Accounting service for recording events.
            billable_methods: Methods to meter. If None, meters all.
        """
        self._accounting_service = accounting_service
        self._billable_methods = set(billable_methods) if billable_methods else None

    def intercept_service(
        self,
        continuation: Callable,
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler:
        """Intercept the gRPC call for metering.

        Args:
            continuation: Next handler in the chain.
            handler_call_details: Call details.

        Returns:
            RPC method handler.
        """
        method = handler_call_details.method
        handler = continuation(handler_call_details)

        # Check if this method should be metered
        if not self._should_meter(method):
            return handler

        return self._create_metered_handler(handler, method, handler_call_details)

    def _should_meter(self, method: str) -> bool:
        """Check if method should be metered.

        Args:
            method: Full method name.

        Returns:
            True if should meter.
        """
        if self._billable_methods is None:
            return True

        method_name = method.split("/")[-1] if "/" in method else method
        return method_name in self._billable_methods

    def _create_metered_handler(
        self,
        handler: grpc.RpcMethodHandler | None,
        method: str,
        _call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        """Create a metered wrapper for the handler.

        Args:
            handler: Original handler.
            method: Method name.
            call_details: Call details.

        Returns:
            Wrapped handler.
        """
        if handler is None:
            return None

        if handler.unary_unary:
            return grpc.unary_unary_rpc_method_handler(
                self._wrap_metered(handler.unary_unary, method),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        elif handler.unary_stream:
            return grpc.unary_stream_rpc_method_handler(
                self._wrap_metered_stream(handler.unary_stream, method),
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        return handler

    def _wrap_metered(
        self,
        handler: Callable,
        method: str,
    ) -> Callable:
        """Wrap a handler with metering.

        Args:
            handler: Original handler.
            method: Method name.

        Returns:
            Wrapped handler.
        """

        def wrapped(request: Any, context: grpc.ServicerContext) -> Any:
            """Record usage around a unary handler invocation."""
            start_time = time.time()
            try:
                result = handler(request, context)
                duration = time.time() - start_time
                self._record_usage(context, method, duration, success=True)
                return result
            except Exception:
                duration = time.time() - start_time
                self._record_usage(context, method, duration, success=False)
                raise

        return wrapped

    def _wrap_metered_stream(
        self,
        handler: Callable,
        method: str,
    ) -> Callable:
        """Wrap a stream handler with metering.

        Args:
            handler: Original handler.
            method: Method name.

        Returns:
            Wrapped handler.
        """

        def wrapped(request: Any, context: grpc.ServicerContext) -> Any:
            """Record usage around a streaming handler invocation."""
            start_time = time.time()
            try:
                yield from handler(request, context)
                duration = time.time() - start_time
                self._record_usage(context, method, duration, success=True)
            except Exception:
                duration = time.time() - start_time
                self._record_usage(context, method, duration, success=False)
                raise

        return wrapped

    def _record_usage(
        self,
        context: grpc.ServicerContext,
        method: str,
        duration: float,
        success: bool,
    ) -> None:
        """Record a usage event for a metered RPC.

        Not implemented. See the class docstring: the audit flagged this
        as a silent billing stub, and the real fix requires a product
        decision about which RPCs are billable and how ``run_id`` flows
        into auth context. Raising here so that anyone installing this
        interceptor on a live gRPC server fails loudly instead of
        dropping billable events on the floor.
        """
        del context, method, duration, success
        raise NotImplementedError(
            "MeteringInterceptor._record_usage is not implemented. "
            "Per-RPC metering needs a run_id attribution contract; use "
            "the HTTP /api/v1/usage/event endpoint for explicit "
            "training-progress events until that contract exists."
        )


def get_auth_context(context: grpc.ServicerContext) -> AuthContext:
    """Get auth context from gRPC servicer context.

    Args:
        context: gRPC servicer context.

    Returns:
        AuthContext (may be unauthenticated).
    """
    return getattr(context, "auth", AuthContext())


def require_authenticated(context: grpc.ServicerContext) -> AuthContext:
    """Require authentication on gRPC context.

    Args:
        context: gRPC servicer context.

    Returns:
        AuthContext.

    Raises:
        grpc.RpcError: If not authenticated.
    """
    auth = get_auth_context(context)
    if not auth.is_authenticated:
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "Authentication required")
    return auth


def require_scope(context: grpc.ServicerContext, scope: str) -> AuthContext:
    """Require specific scope on gRPC context.

    Args:
        context: gRPC servicer context.
        scope: Required scope.

    Returns:
        AuthContext.

    Raises:
        grpc.RpcError: If scope not present.
    """
    auth = require_authenticated(context)
    if not auth.has_scope(scope):
        context.abort(
            grpc.StatusCode.PERMISSION_DENIED,
            f"Required scope: {scope}",
        )
    return auth
