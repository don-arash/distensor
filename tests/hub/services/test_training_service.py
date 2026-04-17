"""Contract tests for hub-side TrainingService.

Three of the five RPCs (`ForwardBackward`, `OptimizerStep`, `GetDiagnostics`)
are hub-side stubs and must raise ``NotImplementedError``. Real forward/
backward/step execution happens on workers via ``PipelineScheduler``; real
diagnostics will come from a future worker-side ``GetDiagnostics`` RPC with
hub fan-out (audit item #12).

These tests lock the raise-instead-of-silent-stub contract so a future
implementer can't accidentally reintroduce the previous behaviors —
``LossResult(success=False)`` on a side-channel miss, or
``MemoryInfo`` with hardcoded 1 GB / 2 GB / 1.5 GB constants.
"""

from __future__ import annotations

from absl.testing import absltest

from distensor.hub.registry.jobs import JobRegistry
from distensor.hub.services.training import TrainingServiceImpl
from distensor.proto import (
    DiagnosticsRequest,
    ForwardBackwardRequest,
    OptimizerStepRequest,
)


class TrainingServiceContractTest(absltest.TestCase):
    """Hub TrainingService RPCs that have no real server-side impl must raise."""

    def setUp(self) -> None:
        self.service = TrainingServiceImpl(job_registry=JobRegistry())

    def test_forward_backward_raises(self) -> None:
        with self.assertRaises(NotImplementedError) as cm:
            self.service.ForwardBackward(ForwardBackwardRequest(), context=None)
        self.assertIn("PipelineScheduler", str(cm.exception))

    def test_optimizer_step_raises(self) -> None:
        with self.assertRaises(NotImplementedError) as cm:
            self.service.OptimizerStep(OptimizerStepRequest(), context=None)
        self.assertIn("workers", str(cm.exception))

    def test_get_diagnostics_raises(self) -> None:
        """GetDiagnostics was returning hardcoded 1/2/1.5 GB memory constants."""
        with self.assertRaises(NotImplementedError) as cm:
            self.service.GetDiagnostics(DiagnosticsRequest(), context=None)
        self.assertIn("worker", str(cm.exception).lower())


if __name__ == "__main__":
    absltest.main()
