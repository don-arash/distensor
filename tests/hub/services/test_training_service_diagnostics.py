"""Integration tests for hub TrainingService.GetDiagnostics fan-out.

Uses a stub ``worker_client_factory`` to return canned per-worker responses
without standing up real workers. Verifies:

* Allocated/reserved bytes are summed across workers.
* Peak is reported as the max of per-worker peaks.
* Missing ``peak_allocated_supported`` on all workers zeros out the peak.
* JobNotFoundError raises when assigned_nodes is empty.
* Any worker failure aborts with INTERNAL and names the offending worker.
"""

from __future__ import annotations

import unittest
from unittest import mock

import grpc

from distensor.core.exceptions import JobNotFoundError
from distensor.hub.registry.jobs import JobRegistry
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.services.training import TrainingServiceImpl
from distensor.proto import (
    DiagnosticsRequest,
    JobId,
    MemoryInfo,
    WorkerDiagnosticsResponse,
)


class _AbortRaised(RuntimeError):
    """Sentinel mirroring grpc.ServicerContext.abort raising to unwind."""


def _worker_response(
    *,
    worker_id: str,
    allocated: int,
    reserved: int,
    peak: int,
    peak_supported: bool = True,
    backend: str = "cuda",
) -> WorkerDiagnosticsResponse:
    return WorkerDiagnosticsResponse(
        worker_id=worker_id,
        backend_type=backend,
        memory=MemoryInfo(
            allocated_bytes=allocated,
            reserved_bytes=reserved,
            peak_allocated_bytes=peak,
        ),
        peak_allocated_supported=peak_supported,
    )


class TestTrainingServiceDiagnostics(unittest.TestCase):
    def _make_service_with_job(
        self,
        responses_by_node: dict[str, WorkerDiagnosticsResponse],
    ) -> tuple[TrainingServiceImpl, str]:
        job_registry = JobRegistry()
        node_registry = NodeRegistry()
        job_id = job_registry.create(user_id="u", total_steps=1)
        job_registry.assign_nodes(job_id, list(responses_by_node.keys()))

        def factory(node_id: str):
            client = mock.MagicMock()
            client.get_diagnostics.return_value = responses_by_node[node_id]
            return client

        svc = TrainingServiceImpl(
            job_registry=job_registry,
            node_registry=node_registry,
            worker_client_factory=factory,
        )
        return svc, job_id

    def test_aggregates_sum_allocated_and_max_peak(self) -> None:
        responses = {
            "w1": _worker_response(worker_id="w1", allocated=100, reserved=200, peak=150),
            "w2": _worker_response(worker_id="w2", allocated=300, reserved=400, peak=500),
        }
        svc, job_id = self._make_service_with_job(responses)

        diag = svc.GetDiagnostics(
            DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=mock.MagicMock()
        )

        self.assertEqual(diag.memory.allocated_bytes, 400)
        self.assertEqual(diag.memory.reserved_bytes, 600)
        self.assertEqual(diag.memory.peak_allocated_bytes, 500)

    def test_aggregates_three_workers_peak_is_max_not_sum(self) -> None:
        """With 3 workers, peak=max(300,100,200)=300 disambiguates sum vs max."""
        responses = {
            "w1": _worker_response(worker_id="w1", allocated=1000, reserved=2000, peak=300),
            "w2": _worker_response(worker_id="w2", allocated=2500, reserved=3000, peak=100),
            "w3": _worker_response(worker_id="w3", allocated=500, reserved=1500, peak=200),
        }
        svc, job_id = self._make_service_with_job(responses)

        diag = svc.GetDiagnostics(
            DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=mock.MagicMock()
        )

        self.assertEqual(diag.memory.allocated_bytes, 4000)  # 1000+2500+500
        self.assertEqual(diag.memory.reserved_bytes, 6500)  # 2000+3000+1500
        self.assertEqual(diag.memory.peak_allocated_bytes, 300)  # max, not sum (600)

    def test_peak_zero_when_no_worker_supports_peak(self) -> None:
        responses = {
            "w1": _worker_response(
                worker_id="w1",
                allocated=100,
                reserved=200,
                peak=0,
                peak_supported=False,
                backend="mps",
            ),
            "w2": _worker_response(
                worker_id="w2",
                allocated=50,
                reserved=75,
                peak=0,
                peak_supported=False,
                backend="mps",
            ),
        }
        svc, job_id = self._make_service_with_job(responses)

        diag = svc.GetDiagnostics(
            DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=mock.MagicMock()
        )

        self.assertEqual(diag.memory.allocated_bytes, 150)
        self.assertEqual(diag.memory.reserved_bytes, 275)
        self.assertEqual(diag.memory.peak_allocated_bytes, 0)

    def test_peak_ignores_unsupported_worker_peaks(self) -> None:
        """Mixed peak support: max is taken only over supported workers.

        The MPS worker here reports ``peak=9999`` as junk (not trustworthy
        since ``peak_allocated_supported=False``). The aggregator must
        pick the CUDA worker's real 250, not the junk 9999.
        """
        responses = {
            "w-cuda": _worker_response(worker_id="w-cuda", allocated=100, reserved=200, peak=250),
            "w-mps": _worker_response(
                worker_id="w-mps",
                allocated=40,
                reserved=50,
                peak=9999,
                peak_supported=False,
                backend="mps",
            ),
        }
        svc, job_id = self._make_service_with_job(responses)

        diag = svc.GetDiagnostics(
            DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=mock.MagicMock()
        )

        self.assertEqual(diag.memory.allocated_bytes, 140)
        self.assertEqual(diag.memory.reserved_bytes, 250)
        self.assertEqual(diag.memory.peak_allocated_bytes, 250)

    def test_request_flags_propagate_to_workers(self) -> None:
        """include_* flags on the hub request are forwarded to each worker."""
        captured_requests: list = []

        def factory(node_id: str):
            client = mock.MagicMock()

            def capture(req, timeout=None):
                del timeout
                captured_requests.append((node_id, req))
                return _worker_response(worker_id=node_id, allocated=1, reserved=1, peak=1)

            client.get_diagnostics.side_effect = capture
            return client

        job_registry = JobRegistry()
        job_id = job_registry.create(user_id="u", total_steps=1)
        job_registry.assign_nodes(job_id, ["w1", "w2"])
        svc = TrainingServiceImpl(
            job_registry=job_registry,
            node_registry=NodeRegistry(),
            worker_client_factory=factory,
        )

        svc.GetDiagnostics(
            DiagnosticsRequest(
                job_id=JobId(uuid=job_id),
                include_gradients=True,
                include_weights=True,
                include_optimizer_state=True,
                layer_patterns=["layers.0", "layers.1"],
            ),
            context=mock.MagicMock(),
        )

        self.assertEqual(len(captured_requests), 2)
        for _nid, req in captured_requests:
            self.assertTrue(req.include_gradients)
            self.assertFalse(req.include_activations)
            self.assertTrue(req.include_weights)
            self.assertTrue(req.include_optimizer_state)
            self.assertEqual(list(req.layer_patterns), ["layers.0", "layers.1"])
            self.assertEqual(req.job_id.uuid, job_id)

    def test_missing_job_aborts_not_found(self) -> None:
        svc = TrainingServiceImpl(
            job_registry=JobRegistry(),
            node_registry=NodeRegistry(),
            worker_client_factory=lambda _nid: mock.MagicMock(),
        )
        context = mock.MagicMock()
        context.abort.side_effect = _AbortRaised("aborted")

        with self.assertRaises(_AbortRaised):
            svc.GetDiagnostics(DiagnosticsRequest(job_id=JobId(uuid="missing")), context=context)

        context.abort.assert_called_once()
        status_code, msg = context.abort.call_args[0]
        self.assertEqual(status_code, grpc.StatusCode.NOT_FOUND)
        self.assertIn("missing", msg)

    def test_empty_assigned_nodes_raises_job_not_found(self) -> None:
        job_registry = JobRegistry()
        job_id = job_registry.create(user_id="u", total_steps=1)
        # Do not call assign_nodes — assigned_nodes stays empty.

        svc = TrainingServiceImpl(
            job_registry=job_registry,
            node_registry=NodeRegistry(),
            worker_client_factory=lambda _nid: mock.MagicMock(),
        )
        with self.assertRaises(JobNotFoundError) as cm:
            svc.GetDiagnostics(
                DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=mock.MagicMock()
            )
        self.assertIn(job_id, str(cm.exception))

    def test_worker_rpc_failure_aborts_internal_with_worker_id(self) -> None:
        job_registry = JobRegistry()
        job_id = job_registry.create(user_id="u", total_steps=1)
        job_registry.assign_nodes(job_id, ["w-good", "w-bad"])

        def factory(node_id: str):
            client = mock.MagicMock()
            if node_id == "w-bad":
                client.get_diagnostics.side_effect = RuntimeError("worker unreachable")
            else:
                client.get_diagnostics.return_value = _worker_response(
                    worker_id=node_id, allocated=10, reserved=20, peak=30
                )
            return client

        svc = TrainingServiceImpl(
            job_registry=job_registry,
            node_registry=NodeRegistry(),
            worker_client_factory=factory,
        )
        context = mock.MagicMock()
        context.abort.side_effect = _AbortRaised("aborted")

        with self.assertRaises(_AbortRaised):
            svc.GetDiagnostics(DiagnosticsRequest(job_id=JobId(uuid=job_id)), context=context)

        context.abort.assert_called_once()
        status_code, msg = context.abort.call_args[0]
        self.assertEqual(status_code, grpc.StatusCode.INTERNAL)
        self.assertIn("w-bad", msg)
        self.assertIn("worker unreachable", msg)


if __name__ == "__main__":
    unittest.main()
