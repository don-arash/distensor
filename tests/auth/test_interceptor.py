"""Tests for gRPC auth interceptors."""

from unittest import mock

import grpc
from absl.testing import absltest

from distensor.auth.api_key import APIKey
from distensor.auth.interceptor import (
    AUTH_METADATA_KEY,
    ClientAuthInterceptor,
    ClientStreamStreamInterceptor,
    ClientStreamUnaryInterceptor,
    ClientUnaryStreamInterceptor,
    HubAuthInterceptor,
    create_auth_interceptors,
)


def _make_unary_handler(fn) -> grpc.RpcMethodHandler:
    """Build a real unary-unary handler so HubAuthInterceptor's wrapping path runs."""
    return grpc.unary_unary_rpc_method_handler(
        fn,
        request_deserializer=lambda b: b,
        response_serializer=lambda v: v,
    )


class ClientAuthInterceptorTest(absltest.TestCase):
    def test_adds_api_key_to_metadata(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptor = ClientAuthInterceptor(api_key=key)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = []
        call_details.method = "/test/Method"
        call_details.timeout = 30.0
        call_details.credentials = None
        call_details.wait_for_ready = None
        call_details.compression = None

        continuation = mock.MagicMock()
        continuation.return_value = "response"

        result = interceptor.intercept_unary_unary(continuation, call_details, "request")

        self.assertEqual(result, "response")
        call_args = continuation.call_args
        new_details = call_args[0][0]
        self.assertIn((AUTH_METADATA_KEY, key.value), new_details.metadata)

    def test_preserves_existing_metadata(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptor = ClientAuthInterceptor(api_key=key)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = [("existing", "value")]
        call_details.method = "/test/Method"
        call_details.timeout = 30.0
        call_details.credentials = None
        call_details.wait_for_ready = None
        call_details.compression = None

        continuation = mock.MagicMock()

        interceptor.intercept_unary_unary(continuation, call_details, "request")

        call_args = continuation.call_args
        new_details = call_args[0][0]
        self.assertIn(("existing", "value"), new_details.metadata)
        self.assertIn((AUTH_METADATA_KEY, key.value), new_details.metadata)

    def test_no_api_key_passes_through(self) -> None:
        interceptor = ClientAuthInterceptor(api_key=None)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = []

        continuation = mock.MagicMock()
        continuation.return_value = "response"

        result = interceptor.intercept_unary_unary(continuation, call_details, "request")

        self.assertEqual(result, "response")
        continuation.assert_called_once_with(call_details, "request")


class ClientStreamUnaryInterceptorTest(absltest.TestCase):
    def test_adds_api_key_to_streaming_request(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptor = ClientStreamUnaryInterceptor(api_key=key)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = []
        call_details.method = "/test/Method"
        call_details.timeout = 30.0
        call_details.credentials = None
        call_details.wait_for_ready = None
        call_details.compression = None

        continuation = mock.MagicMock()
        request_iterator = iter([1, 2, 3])

        interceptor.intercept_stream_unary(continuation, call_details, request_iterator)

        call_args = continuation.call_args
        new_details = call_args[0][0]
        self.assertIn((AUTH_METADATA_KEY, key.value), new_details.metadata)


class ClientUnaryStreamInterceptorTest(absltest.TestCase):
    def test_adds_api_key_to_unary_stream_request(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptor = ClientUnaryStreamInterceptor(api_key=key)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = []
        call_details.method = "/test/Method"
        call_details.timeout = 30.0
        call_details.credentials = None
        call_details.wait_for_ready = None
        call_details.compression = None

        continuation = mock.MagicMock()

        interceptor.intercept_unary_stream(continuation, call_details, "request")

        call_args = continuation.call_args
        new_details = call_args[0][0]
        self.assertIn((AUTH_METADATA_KEY, key.value), new_details.metadata)


class ClientStreamStreamInterceptorTest(absltest.TestCase):
    def test_adds_api_key_to_bidi_stream_request(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptor = ClientStreamStreamInterceptor(api_key=key)

        call_details = mock.MagicMock(spec=grpc.ClientCallDetails)
        call_details.metadata = []
        call_details.method = "/test/Method"
        call_details.timeout = 30.0
        call_details.credentials = None
        call_details.wait_for_ready = None
        call_details.compression = None

        continuation = mock.MagicMock()
        request_iterator = iter([1, 2, 3])

        interceptor.intercept_stream_stream(continuation, call_details, request_iterator)

        call_args = continuation.call_args
        new_details = call_args[0][0]
        self.assertIn((AUTH_METADATA_KEY, key.value), new_details.metadata)


class HubAuthInterceptorTest(absltest.TestCase):
    def test_allows_valid_key(self) -> None:
        interceptor = HubAuthInterceptor()

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = [
            (AUTH_METADATA_KEY, "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        ]

        continuation = mock.MagicMock()
        continuation.return_value = _make_unary_handler(lambda _req, _ctx: "ok")

        result = interceptor.intercept_service(continuation, handler_details)

        self.assertIsNotNone(result)
        continuation.assert_called_once()

    def test_rejects_missing_key(self) -> None:
        interceptor = HubAuthInterceptor()

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = []

        continuation = mock.MagicMock()

        result = interceptor.intercept_service(continuation, handler_details)

        # Should return unauthenticated handler
        self.assertIsNotNone(result)
        continuation.assert_not_called()

    def test_rejects_invalid_key(self) -> None:
        interceptor = HubAuthInterceptor()

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = [(AUTH_METADATA_KEY, "invalid_key")]

        continuation = mock.MagicMock()

        result = interceptor.intercept_service(continuation, handler_details)

        # Should return unauthenticated handler
        self.assertIsNotNone(result)
        continuation.assert_not_called()

    def test_skips_health_check(self) -> None:
        interceptor = HubAuthInterceptor()

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/grpc.health.v1.Health/Check"
        handler_details.invocation_metadata = []  # No auth

        continuation = mock.MagicMock()
        continuation.return_value = "handler"

        result = interceptor.intercept_service(continuation, handler_details)

        self.assertEqual(result, "handler")
        continuation.assert_called_once()

    def test_custom_skip_methods(self) -> None:
        interceptor = HubAuthInterceptor(skip_methods={"/custom/Method"})

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/custom/Method"
        handler_details.invocation_metadata = []

        continuation = mock.MagicMock()
        continuation.return_value = "handler"

        result = interceptor.intercept_service(continuation, handler_details)

        self.assertEqual(result, "handler")

    def test_custom_validator(self) -> None:
        def custom_validator(key: str) -> tuple[bool, str | None, str | None]:
            if key == "custom_secret":
                return True, "custom_user", None
            return False, None, None

        interceptor = HubAuthInterceptor(validator=custom_validator)

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = [(AUTH_METADATA_KEY, "custom_secret")]

        continuation = mock.MagicMock()
        continuation.return_value = _make_unary_handler(lambda _req, _ctx: "ok")

        result = interceptor.intercept_service(continuation, handler_details)

        self.assertIsNotNone(result)
        continuation.assert_called_once()

    def test_valid_key_injects_auth_context(self) -> None:
        def custom_validator(_key: str) -> tuple[bool, str | None, str | None]:
            return True, None, "provider-123"

        interceptor = HubAuthInterceptor(validator=custom_validator)

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = [(AUTH_METADATA_KEY, "any")]

        captured = {}

        def inner(_req, ctx):
            captured["auth"] = ctx.auth
            return "ok"

        continuation = mock.MagicMock(return_value=_make_unary_handler(inner))
        handler = interceptor.intercept_service(continuation, handler_details)

        self.assertIsNotNone(handler)
        ctx = mock.MagicMock(spec=grpc.ServicerContext)
        handler.unary_unary(None, ctx)

        self.assertEqual(captured["auth"].provider_id, "provider-123")
        self.assertIsNone(captured["auth"].user_id)

    def test_custom_validator_rejection(self) -> None:
        def custom_validator(_key: str) -> tuple[bool, str | None, str | None]:
            return False, None, None

        interceptor = HubAuthInterceptor(validator=custom_validator)

        handler_details = mock.MagicMock(spec=grpc.HandlerCallDetails)
        handler_details.method = "/distensor/TestMethod"
        handler_details.invocation_metadata = [
            (AUTH_METADATA_KEY, "dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        ]

        continuation = mock.MagicMock()

        interceptor.intercept_service(continuation, handler_details)

        # Should be rejected despite valid format
        continuation.assert_not_called()


class CreateAuthInterceptorsTest(absltest.TestCase):
    def test_creates_all_interceptor_types(self) -> None:
        key = APIKey.parse("dst_live_a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6")
        interceptors = create_auth_interceptors(api_key=key)

        self.assertEqual(len(interceptors), 4)
        self.assertIsInstance(interceptors[0], ClientAuthInterceptor)
        self.assertIsInstance(interceptors[1], ClientStreamUnaryInterceptor)
        self.assertIsInstance(interceptors[2], ClientUnaryStreamInterceptor)
        self.assertIsInstance(interceptors[3], ClientStreamStreamInterceptor)

    def test_creates_interceptors_without_key(self) -> None:
        with mock.patch("distensor.auth.interceptor.load_api_key", return_value=None):
            interceptors = create_auth_interceptors()

        self.assertEqual(len(interceptors), 4)


if __name__ == "__main__":
    absltest.main()
