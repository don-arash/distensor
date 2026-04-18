"""Tests for ComputeServiceImpl.GetDiagnostics worker-side handler.

Verifies that the worker RPC reports real memory numbers from the attached
compute backend, not hardcoded constants. The hub fan-out test
(``tests/hub/services/test_training_service_diagnostics.py``) covers
aggregation; this file covers the leaf.
"""

from __future__ import annotations

import unittest
from unittest import mock

from distensor.node.compute.base import ComputeBackend
from distensor.node.server import TensorBuffer
from distensor.node.services.compute import ComputeServiceImpl
from distensor.proto import WorkerDiagnosticsRequest


class FakeBackend(ComputeBackend):
    """Minimal backend that returns canned memory numbers."""

    def __init__(
        self,
        *,
        allocated: int,
        reserved: int,
        peak: int | None,
        device_type: str = "cuda",
    ) -> None:
        self._allocated = allocated
        self._reserved = reserved
        self._peak = peak
        self._device_type = device_type

    @property
    def device(self):
        import torch

        return torch.device("cpu")

    @property
    def device_type(self) -> str:
        return self._device_type

    def capabilities(self):
        raise NotImplementedError

    def is_available(self) -> bool:
        return True

    def memory_allocated(self) -> int:
        return self._allocated

    def memory_available(self) -> int:
        return 0

    def memory_reserved(self) -> int:
        return self._reserved

    def peak_memory_allocated(self) -> int | None:
        return self._peak

    def synchronize(self) -> None:
        return None

    def empty_cache(self) -> None:
        return None


class TestGetDiagnostics(unittest.TestCase):
    def _make_service(self, backend: ComputeBackend | None) -> ComputeServiceImpl:
        buffer = TensorBuffer()
        return ComputeServiceImpl(
            node_id="worker-a",
            buffer=buffer,
            shards={},
            device="cpu",
            backend=backend,
        )

    def test_returns_real_backend_memory_with_peak(self) -> None:
        backend = FakeBackend(allocated=123, reserved=456, peak=789, device_type="cuda")
        svc = self._make_service(backend)

        resp = svc.GetDiagnostics(WorkerDiagnosticsRequest(), context=mock.MagicMock())

        self.assertEqual(resp.worker_id, "worker-a")
        self.assertEqual(resp.backend_type, "cuda")
        self.assertEqual(resp.memory.allocated_bytes, 123)
        self.assertEqual(resp.memory.reserved_bytes, 456)
        self.assertEqual(resp.memory.peak_allocated_bytes, 789)
        self.assertTrue(resp.peak_allocated_supported)
        self.assertGreater(resp.timestamp_ms, 0)

    def test_peak_unsupported_sets_capability_false(self) -> None:
        """A backend that can't report peak gets peak_allocated_supported=False."""
        backend = FakeBackend(allocated=100, reserved=200, peak=None, device_type="mps")
        svc = self._make_service(backend)

        resp = svc.GetDiagnostics(WorkerDiagnosticsRequest(), context=mock.MagicMock())

        self.assertEqual(resp.backend_type, "mps")
        self.assertEqual(resp.memory.allocated_bytes, 100)
        self.assertEqual(resp.memory.reserved_bytes, 200)
        self.assertEqual(resp.memory.peak_allocated_bytes, 0)
        self.assertFalse(resp.peak_allocated_supported)

    def test_memory_numbers_match_backend_stats_exactly(self) -> None:
        """Response bytes equal what backend.memory_stats() returned."""
        backend = FakeBackend(
            allocated=1_234_567,
            reserved=7_654_321,
            peak=9_999_999,
            device_type="cuda",
        )
        svc = self._make_service(backend)

        resp = svc.GetDiagnostics(WorkerDiagnosticsRequest(), context=mock.MagicMock())
        stats = backend.memory_stats()

        self.assertEqual(resp.memory.allocated_bytes, stats["allocated"])
        self.assertEqual(resp.memory.reserved_bytes, stats["reserved"])
        self.assertEqual(resp.memory.peak_allocated_bytes, stats["peak_allocated"])

    def test_real_cpu_backend_reports_nonzero_allocated(self) -> None:
        """End-to-end with a real CPUBackend: the RSS probe must be > 0.

        Guards the acceptance criterion that diagnostics return real
        numbers, not the old hardcoded 1 GB / 2 GB / 1.5 GB constants.
        """
        from distensor.node.compute.cpu import CPUBackend

        backend = CPUBackend()
        svc = self._make_service(backend)

        resp = svc.GetDiagnostics(WorkerDiagnosticsRequest(), context=mock.MagicMock())

        self.assertEqual(resp.backend_type, "cpu")
        self.assertGreater(resp.memory.allocated_bytes, 0)
        self.assertTrue(resp.peak_allocated_supported)
        self.assertGreaterEqual(resp.memory.peak_allocated_bytes, resp.memory.allocated_bytes)
        # None of the old constants (1 GB / 2 GB / 1.5 GB exactly) should appear.
        self.assertNotEqual(resp.memory.allocated_bytes, 1 * 1024**3)
        self.assertNotEqual(resp.memory.reserved_bytes, 2 * 1024**3)
        self.assertNotEqual(resp.memory.peak_allocated_bytes, 1_610_612_736)

    def test_no_backend_aborts_failed_precondition(self) -> None:
        import grpc

        class _AbortRaised(RuntimeError):
            """Sentinel mirroring grpc.ServicerContext.abort raising to unwind."""

        svc = self._make_service(backend=None)
        context = mock.MagicMock()
        context.abort.side_effect = _AbortRaised("aborted")

        with self.assertRaises(_AbortRaised):
            svc.GetDiagnostics(WorkerDiagnosticsRequest(), context=context)

        context.abort.assert_called_once()
        status_code, msg = context.abort.call_args[0]
        self.assertEqual(status_code, grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn("worker-a", msg)


if __name__ == "__main__":
    unittest.main()
