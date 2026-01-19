"""Tests for hub.registry.topology module extensions."""

from absl.testing import absltest

from distensor.hub.registry.topology import TopologyRegistry


class TopologyAssignWithPlacementTest(absltest.TestCase):
    """Tests for assign_with_placement method."""

    def setUp(self) -> None:
        self.registry = TopologyRegistry()

    def test_basic_assignment_with_placement(self) -> None:
        node_ids = ["n1", "n2", "n3", "n4"]
        assignment = self.registry.assign_with_placement(
            job_id="test-job",
            node_ids=node_ids,
            dp_degree=2,
            tp_degree=2,
            pp_degree=1,
        )

        self.assertEqual(assignment.dp_degree, 2)
        self.assertEqual(assignment.tp_degree, 2)
        self.assertEqual(assignment.pp_degree, 1)
        self.assertEqual(len(assignment.positions), 4)

    def test_placement_preserves_order(self) -> None:
        # Specific ordering from planner
        node_ids = ["h1", "h2", "a1", "a2"]

        assignment = self.registry.assign_with_placement(
            job_id="test-job",
            node_ids=node_ids,
            dp_degree=2,
            tp_degree=2,
            pp_degree=1,
        )

        # First DP replica should use h1, h2 (indices 0, 1)
        dp0_nodes = [p.node_id for p in assignment.positions if p.dp_rank == 0]
        self.assertEqual(sorted(dp0_nodes), ["h1", "h2"])

        # Second DP replica should use a1, a2 (indices 2, 3)
        dp1_nodes = [p.node_id for p in assignment.positions if p.dp_rank == 1]
        self.assertEqual(sorted(dp1_nodes), ["a1", "a2"])

    def test_tp_groups_contiguous(self) -> None:
        # With the placement order, TP groups should be contiguous
        node_ids = ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"]

        assignment = self.registry.assign_with_placement(
            job_id="test-job",
            node_ids=node_ids,
            dp_degree=2,
            tp_degree=2,
            pp_degree=2,
        )

        # Check that each TP group at a specific (dp, pp) has expected nodes
        # Order: DP outer, PP, TP inner
        # dp=0, pp=0: n1 (tp=0), n2 (tp=1)
        # dp=0, pp=1: n3 (tp=0), n4 (tp=1)
        # dp=1, pp=0: n5 (tp=0), n6 (tp=1)
        # dp=1, pp=1: n7 (tp=0), n8 (tp=1)

        tp_group_00 = assignment.get_tp_group(dp_rank=0, pp_stage=0)
        self.assertEqual(set(tp_group_00), {"n1", "n2"})

        tp_group_01 = assignment.get_tp_group(dp_rank=0, pp_stage=1)
        self.assertEqual(set(tp_group_01), {"n3", "n4"})

        tp_group_10 = assignment.get_tp_group(dp_rank=1, pp_stage=0)
        self.assertEqual(set(tp_group_10), {"n5", "n6"})

    def test_insufficient_nodes_raises(self) -> None:
        node_ids = ["n1", "n2"]

        with self.assertRaises(ValueError) as cm:
            self.registry.assign_with_placement(
                job_id="test-job",
                node_ids=node_ids,
                dp_degree=2,
                tp_degree=2,
                pp_degree=1,
            )
        self.assertIn("Need 4 nodes", str(cm.exception))

    def test_assignment_stored_in_registry(self) -> None:
        node_ids = ["n1", "n2"]
        self.registry.assign_with_placement(
            job_id="test-job",
            node_ids=node_ids,
            dp_degree=1,
            tp_degree=2,
            pp_degree=1,
        )

        assignment = self.registry.get("test-job")
        self.assertIsNotNone(assignment)
        self.assertEqual(assignment.job_id, "test-job")

    def test_get_node_position_after_placement(self) -> None:
        node_ids = ["n1", "n2", "n3", "n4"]
        self.registry.assign_with_placement(
            job_id="test-job",
            node_ids=node_ids,
            dp_degree=2,
            tp_degree=2,
            pp_degree=1,
        )

        pos = self.registry.get_node_position("test-job", "n3")
        self.assertIsNotNone(pos)
        # n3 is at index 2, which is dp=1, pp=0, tp=0
        self.assertEqual(pos.dp_rank, 1)
        self.assertEqual(pos.tp_rank, 0)
        self.assertEqual(pos.pp_stage, 0)


if __name__ == "__main__":
    absltest.main()
