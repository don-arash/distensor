"""Tests for retry module."""

from unittest.mock import MagicMock

import grpc
from absl.testing import absltest

from distensor.comm.retry import (
    NON_RETRYABLE_CODES,
    RETRYABLE_CODES,
    RetryConfig,
    calculate_backoff,
    is_retryable,
    retry_call,
)
from distensor.core.exceptions import CommunicationError, RetryExhaustedError


class _MockRpcError(grpc.RpcError):
    """Mock gRPC error for testing."""

    def __init__(self, code: grpc.StatusCode, details: str = "") -> None:
        super().__init__()
        self._code = code
        self._details = details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


class RetryConfigTest(absltest.TestCase):
    def test_default_values(self) -> None:
        config = RetryConfig()
        self.assertEqual(config.max_retries, 3)
        self.assertEqual(config.base_delay_seconds, 0.5)
        self.assertEqual(config.max_delay_seconds, 30.0)
        self.assertEqual(config.exponential_base, 2.0)
        self.assertTrue(config.jitter)

    def test_custom_values(self) -> None:
        config = RetryConfig(
            max_retries=5,
            base_delay_seconds=1.0,
            max_delay_seconds=60.0,
            exponential_base=3.0,
            jitter=False,
        )
        self.assertEqual(config.max_retries, 5)
        self.assertEqual(config.base_delay_seconds, 1.0)
        self.assertFalse(config.jitter)


class IsRetryableTest(absltest.TestCase):
    def test_retryable_codes(self) -> None:
        for code in RETRYABLE_CODES:
            self.assertTrue(is_retryable(code), f"{code} should be retryable")

    def test_non_retryable_codes(self) -> None:
        for code in NON_RETRYABLE_CODES:
            self.assertFalse(is_retryable(code), f"{code} should not be retryable")

    def test_other_codes_not_retryable(self) -> None:
        self.assertFalse(is_retryable(grpc.StatusCode.OK))
        self.assertFalse(is_retryable(grpc.StatusCode.CANCELLED))
        self.assertFalse(is_retryable(grpc.StatusCode.INTERNAL))


class CalculateBackoffTest(absltest.TestCase):
    def test_exponential_growth(self) -> None:
        config = RetryConfig(base_delay_seconds=1.0, exponential_base=2.0, jitter=False)
        self.assertAlmostEqual(calculate_backoff(0, config), 1.0)
        self.assertAlmostEqual(calculate_backoff(1, config), 2.0)
        self.assertAlmostEqual(calculate_backoff(2, config), 4.0)
        self.assertAlmostEqual(calculate_backoff(3, config), 8.0)

    def test_max_delay_cap(self) -> None:
        config = RetryConfig(
            base_delay_seconds=1.0,
            max_delay_seconds=5.0,
            exponential_base=2.0,
            jitter=False,
        )
        self.assertAlmostEqual(calculate_backoff(10, config), 5.0)

    def test_jitter_within_range(self) -> None:
        config = RetryConfig(base_delay_seconds=1.0, jitter=True)
        for _ in range(100):
            delay = calculate_backoff(0, config)
            self.assertGreaterEqual(delay, 0.5)
            self.assertLessEqual(delay, 1.5)


class RetryCallTest(absltest.TestCase):
    def test_success_first_try(self) -> None:
        func = MagicMock(return_value="success")
        result = retry_call(func, RetryConfig(max_retries=3))
        self.assertEqual(result, "success")
        func.assert_called_once()

    def test_success_after_retries(self) -> None:
        mock_error = _MockRpcError(grpc.StatusCode.UNAVAILABLE, "temporary failure")

        call_count = [0]

        def flaky_func() -> str:
            call_count[0] += 1
            if call_count[0] < 3:
                raise mock_error
            return "success"

        config = RetryConfig(max_retries=3, base_delay_seconds=0.01, jitter=False)
        result = retry_call(flaky_func, config)
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 3)

    def test_exhausted_retries(self) -> None:
        mock_error = _MockRpcError(grpc.StatusCode.UNAVAILABLE, "always fails")

        func = MagicMock(side_effect=mock_error)
        config = RetryConfig(max_retries=2, base_delay_seconds=0.01, jitter=False)

        with self.assertRaises(RetryExhaustedError) as cm:
            retry_call(func, config)

        self.assertIn("3 attempts failed", str(cm.exception))
        self.assertEqual(func.call_count, 3)

    def test_non_retryable_error_immediate(self) -> None:
        mock_error = _MockRpcError(grpc.StatusCode.INVALID_ARGUMENT, "bad request")

        func = MagicMock(side_effect=mock_error)
        config = RetryConfig(max_retries=3)

        with self.assertRaises(CommunicationError) as cm:
            retry_call(func, config)

        self.assertIn("INVALID_ARGUMENT", str(cm.exception))
        func.assert_called_once()

    def test_non_idempotent_deadline_exceeded(self) -> None:
        mock_error = _MockRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "timeout")

        func = MagicMock(side_effect=mock_error)
        config = RetryConfig(max_retries=3)

        with self.assertRaises(CommunicationError) as cm:
            retry_call(func, config, idempotent=False)

        self.assertIn("Non-idempotent", str(cm.exception))
        func.assert_called_once()


if __name__ == "__main__":
    absltest.main()

