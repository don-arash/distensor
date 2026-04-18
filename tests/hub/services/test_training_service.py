"""Contract tests for hub-side TrainingService.

Two of the five RPCs (``ForwardBackward``, ``OptimizerStep``) are hub-side
stubs and must raise ``NotImplementedError`` — real forward/backward/step
execution happens on workers via ``PipelineScheduler``. ``GetDiagnostics``
is covered by behavior tests in ``test_training_service_diagnostics.py``
now that it does real worker fan-out (audit item #12).
"""

from __future__ import annotations

from absl.testing import absltest

from distensor.hub.registry.jobs import JobRegistry
from distensor.hub.services.training import TrainingServiceImpl
from distensor.proto import (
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


if __name__ == "__main__":
    absltest.main()
