"""Contract tests for MeteringInterceptor.

The interceptor is defined and exported but not installed on any gRPC
server today. Until a product decision lands on per-RPC billable event
attribution (run_id flow), its ``_record_usage`` hook must fail loudly
rather than silently drop events on the floor. See audit item #19 in
``plan/thoughts/claimed_vs_wired_audit.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from absl.testing import absltest

from distensor.cloud.grpc.interceptor import MeteringInterceptor


class MeteringInterceptorContractTest(absltest.TestCase):
    """Lock the "raise, don't silently swallow" contract on _record_usage."""

    def test_record_usage_raises_not_implemented(self) -> None:
        interceptor = MeteringInterceptor(accounting_service=MagicMock())

        with self.assertRaises(NotImplementedError) as cm:
            interceptor._record_usage(
                context=MagicMock(),
                method="/Example/Method",
                duration=0.1,
                success=True,
            )
        # Pointer to the real path must be in the error so operators know
        # where training-progress metering actually lives today.
        self.assertIn("/api/v1/usage/event", str(cm.exception))


if __name__ == "__main__":
    absltest.main()
