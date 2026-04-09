"""Tests for pipeline schedule algorithm compilers."""

from absl.testing import absltest

from distensor.core.config import ParallelConfig
from distensor.sync.groups import WorkerPosition, WorkerTopology
from distensor.training.algorithms.pipeline import InterleavedCompiler


def _make_topology(pp: int = 2) -> WorkerTopology:
    positions = tuple(
        WorkerPosition(worker_id=f"w{i}", dp_rank=0, tp_rank=0, pp_stage=i)
        for i in range(pp)
    )
    return WorkerTopology(
        parallel_config=ParallelConfig(
            data_parallel=1, tensor_parallel=1, pipeline_parallel=pp
        ),
        positions=positions,
    )


class InterleavedCompilerTest(absltest.TestCase):
    def test_compile_raises_not_implemented(self) -> None:
        """InterleavedCompiler.compile() must raise NotImplementedError."""
        compiler = InterleavedCompiler()
        topology = _make_topology(pp=2)
        with self.assertRaises(NotImplementedError) as ctx:
            compiler.compile(topology, num_microbatches=4)
        self.assertIn("not yet implemented", str(ctx.exception))


if __name__ == "__main__":
    absltest.main()
