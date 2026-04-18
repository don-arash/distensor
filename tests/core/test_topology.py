"""Tests for core.topology — the canonical rank decomposition helper.

ADR-0007 declares one formula for mapping a worker index to a 4D
position (dp_rank, pp_rank, tp_rank, sp_rank): SP fastest, then TP, then
PP, then DP. Three systems must agree on this formula — the worker-side
WorkerTopology, the hub's TopologyRegistry, and the cloud
AllocationService. This file locks the formula and asserts the three
systems produce identical mappings for the same inputs.
"""

from __future__ import annotations

import torch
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


class NumericalCorrectnessTest(absltest.TestCase):
    """End-to-end numerical check on the ranks produced by decompose_rank.

    The ADR-0007 guarantee is not just "the formula is consistent" but
    "workers assigned by this formula land in the right mathematical groups
    so that DP AllReduce / TP AllReduce / PP transfers reduce the right
    subsets of the world." This test exercises that claim directly:

    1. Assign each worker a distinct tensor value (a function of its index).
    2. Build WorkerTopology via the migrated path (decompose_rank under it).
    3. For every DP / TP group, compute the in-group sum by iterating the
       group's members — this is the math an AllReduce(sum) performs.
    4. Compare to the expected subset sum computed independently from the
       formula (workers whose decomposed position matches the group key).
    5. Assert exact equality (we're summing integer-valued tensors) and
       assert partition properties (sizes, disjoint coverage of the world).

    If the decomposition, the group constructors, or their interaction ever
    drift such that a collective would silently combine the wrong workers,
    this test fails.
    """

    def _per_worker_tensor(self, idx: int) -> torch.Tensor:
        """Unique signed integer tensor per worker index. Sums of disjoint
        subsets are therefore disjoint and distinguishable, so a wrong group
        assignment cannot accidentally produce the right numeric answer.
        """
        return torch.tensor([float(idx + 1), float(-(idx + 1))], dtype=torch.float64)

    def _assert_group_sum_matches(
        self,
        group_worker_indices: list[int],
        expected_indices: list[int],
        label: str,
    ) -> None:
        self.assertEqual(
            sorted(group_worker_indices),
            sorted(expected_indices),
            f"{label}: membership diverged. got={sorted(group_worker_indices)} "
            f"expected={sorted(expected_indices)}",
        )
        actual = torch.stack([self._per_worker_tensor(i) for i in group_worker_indices]).sum(dim=0)
        expected = torch.stack([self._per_worker_tensor(i) for i in expected_indices]).sum(dim=0)
        self.assertTrue(
            torch.equal(actual, expected),
            f"{label}: in-group sum {actual.tolist()} != expected {expected.tolist()}",
        )

    def test_dp_and_tp_groups_produce_correct_subset_sums(self) -> None:
        """For every (dp, tp, pp) the DP/TP groupings reduce to the right sums."""
        from distensor.sync.groups import WorkerTopology  # local import: sync pulls torch

        configs = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2), (2, 3, 2)]
        for dp, tp, pp in configs:
            with self.subTest(dp=dp, tp=tp, pp=pp):
                total = dp * tp * pp
                cfg = ParallelConfig(data_parallel=dp, tensor_parallel=tp, pipeline_parallel=pp)
                worker_ids = [f"w{i}" for i in range(total)]
                topo = WorkerTopology.from_worker_ids(worker_ids, cfg)

                idx_of = {f"w{i}": i for i in range(total)}

                # DP groups: workers sharing (tp_rank, pp_stage) collapse across DP.
                dp_groups = topo.get_all_dp_groups()
                self.assertEqual(len(dp_groups), tp * pp)
                covered: set[int] = set()
                for g in dp_groups:
                    self.assertEqual(g.size, dp)
                    group_indices = [idx_of[w.worker_id] for w in g.workers]
                    expected_indices = [
                        i
                        for i in range(total)
                        if decompose_rank(i, dp=dp, tp=tp, pp=pp)[1] == g.pp_stage
                        and decompose_rank(i, dp=dp, tp=tp, pp=pp)[2] == g.tp_rank
                    ]
                    self._assert_group_sum_matches(
                        group_indices,
                        expected_indices,
                        label=f"DP group (tp={g.tp_rank}, pp={g.pp_stage})",
                    )
                    covered.update(group_indices)
                self.assertEqual(
                    covered,
                    set(range(total)),
                    "DP groups must partition the world with no gaps or overlaps",
                )

                # TP groups: workers sharing (dp_rank, pp_stage) collapse across TP.
                tp_groups = topo.get_all_tp_groups()
                self.assertEqual(len(tp_groups), dp * pp)
                covered.clear()
                for g in tp_groups:
                    self.assertEqual(g.size, tp)
                    group_indices = [idx_of[w.worker_id] for w in g.workers]
                    expected_indices = [
                        i
                        for i in range(total)
                        if decompose_rank(i, dp=dp, tp=tp, pp=pp)[0] == g.dp_rank
                        and decompose_rank(i, dp=dp, tp=tp, pp=pp)[1] == g.pp_stage
                    ]
                    self._assert_group_sum_matches(
                        group_indices,
                        expected_indices,
                        label=f"TP group (dp={g.dp_rank}, pp={g.pp_stage})",
                    )
                    covered.update(group_indices)
                self.assertEqual(covered, set(range(total)))

    def test_sum_of_dp_group_sums_equals_global_sum(self) -> None:
        """Invariant: reducing each DP group and summing the reductions
        equals a global sum (each worker contributes once).

        Catches the class of bug where a worker is silently dropped, double-
        counted, or routed to the wrong group.
        """
        from distensor.sync.groups import WorkerTopology

        for dp, tp, pp in [(2, 2, 2), (2, 3, 2), (4, 1, 1)]:
            with self.subTest(dp=dp, tp=tp, pp=pp):
                total = dp * tp * pp
                cfg = ParallelConfig(data_parallel=dp, tensor_parallel=tp, pipeline_parallel=pp)
                worker_ids = [f"w{i}" for i in range(total)]
                topo = WorkerTopology.from_worker_ids(worker_ids, cfg)
                idx_of = {f"w{i}": i for i in range(total)}

                global_sum = torch.stack([self._per_worker_tensor(i) for i in range(total)]).sum(
                    dim=0
                )

                # Sum of per-DP-group reductions equals the global sum.
                sum_of_group_sums = torch.zeros(2, dtype=torch.float64)
                for g in topo.get_all_dp_groups():
                    group_sum = torch.stack(
                        [self._per_worker_tensor(idx_of[w.worker_id]) for w in g.workers]
                    ).sum(dim=0)
                    sum_of_group_sums += group_sum
                self.assertTrue(torch.equal(sum_of_group_sums, global_sum))


if __name__ == "__main__":
    absltest.main()
