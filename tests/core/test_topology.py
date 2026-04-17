"""Tests for core.topology — the canonical rank decomposition helper.

ADR-0007 declares one formula for mapping a worker index to a 4D
position (dp_rank, pp_rank, tp_rank, sp_rank): SP fastest, then TP, then
PP, then DP. Three systems must agree on this formula — the worker-side
WorkerTopology, the hub's TopologyRegistry, and the cloud
AllocationService. This file locks the formula and asserts the three
systems produce identical mappings for the same inputs.
"""

from __future__ import annotations

from absl.testing import absltest, parameterized

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import InvalidTopologyError
from distensor.core.topology import compose_rank, decompose_rank


class DecomposeRankTest(parameterized.TestCase):
    """Unit tests for decompose_rank."""

    @parameterized.named_parameters(
        # (name, index, dp, tp, pp, sp, expected (dp_rank, pp_rank, tp_rank, sp_rank))
        ("single_worker", 0, 1, 1, 1, 1, (0, 0, 0, 0)),
        ("dp_only_r0", 0, 4, 1, 1, 1, (0, 0, 0, 0)),
        ("dp_only_r3", 3, 4, 1, 1, 1, (3, 0, 0, 0)),
        ("tp_only_r0", 0, 1, 4, 1, 1, (0, 0, 0, 0)),
        ("tp_only_r3", 3, 1, 4, 1, 1, (0, 0, 3, 0)),
        ("pp_only_r0", 0, 1, 1, 4, 1, (0, 0, 0, 0)),
        ("pp_only_r3", 3, 1, 1, 4, 1, (0, 3, 0, 0)),
        # dp=2, tp=2, pp=2, sp=1 — 8 workers. TP varies fastest.
        ("3d_i0", 0, 2, 2, 2, 1, (0, 0, 0, 0)),
        ("3d_i1", 1, 2, 2, 2, 1, (0, 0, 1, 0)),
        ("3d_i2", 2, 2, 2, 2, 1, (0, 1, 0, 0)),
        ("3d_i3", 3, 2, 2, 2, 1, (0, 1, 1, 0)),
        ("3d_i4", 4, 2, 2, 2, 1, (1, 0, 0, 0)),
        ("3d_i5", 5, 2, 2, 2, 1, (1, 0, 1, 0)),
        ("3d_i6", 6, 2, 2, 2, 1, (1, 1, 0, 0)),
        ("3d_i7", 7, 2, 2, 2, 1, (1, 1, 1, 0)),
        # SP also contributes. sp=2 → SP varies even faster than TP.
        ("4d_i0", 0, 2, 2, 2, 2, (0, 0, 0, 0)),
        ("4d_i1", 1, 2, 2, 2, 2, (0, 0, 0, 1)),
        ("4d_i2", 2, 2, 2, 2, 2, (0, 0, 1, 0)),
        ("4d_i3", 3, 2, 2, 2, 2, (0, 0, 1, 1)),
        ("4d_i15", 15, 2, 2, 2, 2, (1, 1, 1, 1)),
    )
    def test_known_values(
        self,
        index: int,
        dp: int,
        tp: int,
        pp: int,
        sp: int,
        expected: tuple[int, int, int, int],
    ) -> None:
        """decompose_rank must produce the expected (dp, pp, tp, sp) tuple."""
        self.assertEqual(decompose_rank(index, dp=dp, tp=tp, pp=pp, sp=sp), expected)

    def test_sp_defaults_to_one(self) -> None:
        """Omitting sp is equivalent to sp=1."""
        for i in range(8):
            self.assertEqual(
                decompose_rank(i, dp=2, tp=2, pp=2),
                decompose_rank(i, dp=2, tp=2, pp=2, sp=1),
            )

    def test_decompose_covers_full_grid_exactly_once(self) -> None:
        """Every valid index maps to a distinct position and covers the grid."""
        for dp, tp, pp, sp in [(2, 2, 2, 1), (4, 1, 1, 1), (2, 3, 2, 1), (2, 2, 2, 2)]:
            total = dp * tp * pp * sp
            seen = {decompose_rank(i, dp=dp, tp=tp, pp=pp, sp=sp) for i in range(total)}
            self.assertEqual(
                len(seen), total, f"duplicate positions for dp={dp} tp={tp} pp={pp} sp={sp}"
            )
            expected_grid = {
                (d, p, t, s)
                for d in range(dp)
                for p in range(pp)
                for t in range(tp)
                for s in range(sp)
            }
            self.assertEqual(seen, expected_grid)

    def test_decompose_and_compose_are_inverses(self) -> None:
        """compose_rank(decompose_rank(i)) == i."""
        for dp, tp, pp, sp in [(1, 1, 1, 1), (2, 2, 2, 1), (2, 3, 2, 2)]:
            total = dp * tp * pp * sp
            for i in range(total):
                dp_r, pp_r, tp_r, sp_r = decompose_rank(i, dp=dp, tp=tp, pp=pp, sp=sp)
                self.assertEqual(
                    compose_rank(
                        dp_rank=dp_r,
                        pp_rank=pp_r,
                        tp_rank=tp_r,
                        sp_rank=sp_r,
                        dp=dp,
                        tp=tp,
                        pp=pp,
                        sp=sp,
                    ),
                    i,
                )

    def test_out_of_range_index_raises(self) -> None:
        with self.assertRaises(InvalidTopologyError):
            decompose_rank(8, dp=2, tp=2, pp=2, sp=1)
        with self.assertRaises(InvalidTopologyError):
            decompose_rank(-1, dp=2, tp=2, pp=2, sp=1)

    def test_non_positive_degree_raises(self) -> None:
        with self.assertRaises(InvalidTopologyError):
            decompose_rank(0, dp=0, tp=1, pp=1)
        with self.assertRaises(InvalidTopologyError):
            decompose_rank(0, dp=1, tp=-1, pp=1)

    def test_compose_out_of_range_raises(self) -> None:
        with self.assertRaises(InvalidTopologyError):
            compose_rank(dp_rank=2, pp_rank=0, tp_rank=0, sp_rank=0, dp=2, tp=2, pp=2)


class CrossCallerEquivalenceTest(absltest.TestCase):
    """Lock ADR-0007: worker-side and hub-side callers MUST agree with the helper.

    If someone open-codes a decomposition anywhere in the fabric, or if the
    shared helper's formula changes without the callers being updated, this
    test fails loudly. Cloud-side AllocationService is covered by its own
    tests (once the DB fixture lands); the helper is the single source of
    truth for all three.
    """

    def _expected_positions(
        self, num_workers: int, dp: int, tp: int, pp: int, sp: int = 1
    ) -> list[tuple[int, int, int, int]]:
        return [decompose_rank(i, dp=dp, tp=tp, pp=pp, sp=sp) for i in range(num_workers)]

    def test_worker_topology_matches_helper(self) -> None:
        """WorkerTopology.from_worker_ids produces the same mapping as the helper."""
        from distensor.sync.groups import WorkerTopology

        for dp, tp, pp in [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2), (2, 3, 2)]:
            cfg = ParallelConfig(data_parallel=dp, tensor_parallel=tp, pipeline_parallel=pp)
            total = dp * tp * pp
            worker_ids = [f"w{i}" for i in range(total)]
            topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

            actual = [(p.dp_rank, p.pp_stage, p.tp_rank, 0) for p in topo.positions]
            expected = self._expected_positions(total, dp, tp, pp)
            self.assertEqual(
                actual,
                expected,
                f"WorkerTopology diverges from decompose_rank for dp={dp} tp={tp} pp={pp}",
            )

    def test_topology_registry_matches_helper(self) -> None:
        """Hub TopologyRegistry.assign produces the same mapping as the helper."""
        from distensor.hub.registry.topology import TopologyRegistry

        for dp, tp, pp in [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2), (2, 3, 2)]:
            total = dp * tp * pp
            node_ids = [f"n{i}" for i in range(total)]
            registry = TopologyRegistry()
            assignment = registry.assign(
                job_id=f"job-{dp}-{tp}-{pp}",
                node_ids=node_ids,
                dp_degree=dp,
                tp_degree=tp,
                pp_degree=pp,
                sp_degree=1,
            )

            actual = [
                (pos.dp_rank, pos.pp_stage, pos.tp_rank, pos.sp_rank)
                for pos in assignment.positions
            ]
            expected = self._expected_positions(total, dp, tp, pp)
            self.assertEqual(
                actual,
                expected,
                f"TopologyRegistry diverges from decompose_rank for dp={dp} tp={tp} pp={pp}",
            )


if __name__ == "__main__":
    absltest.main()
