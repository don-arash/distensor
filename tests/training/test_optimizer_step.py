from absl.testing import absltest

from distensor.training.optimizer_step import distributed_optimizer_step


class _FakeResponse:
    def __init__(self, grad_norm: float) -> None:
        self.grad_norm = grad_norm


class _FakeWorker:
    def __init__(self, grad_norm: float) -> None:
        self._grad_norm = grad_norm
        self.commands: list[str] = []

    def execute_command(self, it):
        cmds = list(it)
        self.commands.extend(cmds)
        # Return one response with grad_norm
        return [_FakeResponse(self._grad_norm)]


class _FakeManager:
    def __init__(self, grad_norm: float) -> None:
        self.worker = _FakeWorker(grad_norm)


class OptimizerStepTest(absltest.TestCase):
    def test_distributed_optimizer_step(self) -> None:
        managers = {
            "w0": _FakeManager(0.9),
            "w1": _FakeManager(1.1),
        }
        max_norm = distributed_optimizer_step(
            managers,
            current_step=4,
            job_id="job",
            grad_clip=0.0,
        )
        self.assertAlmostEqual(max_norm, 1.1)
        # Each worker should have received two commands (sync + opt)
        for m in managers.values():
            self.assertEqual(len(m.worker.commands), 2)


if __name__ == "__main__":
    absltest.main()

