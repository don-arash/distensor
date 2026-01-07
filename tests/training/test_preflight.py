"""Tests for training.preflight module."""

from __future__ import annotations

from absl.testing import absltest

from distensor.mesh.visualization import MeshTopologySnapshot
from distensor.sync.visualization import CommPatternVisualization
from distensor.training.preflight import PreflightReport


class PreflightReportTest(absltest.TestCase):
    def test_creation(self) -> None:
        comm = CommPatternVisualization(
            ascii="test ascii",
            mermaid="test mermaid",
            dot="test dot",
        )
        report = PreflightReport(
            job_id="test-job-123",
            required_workers=8,
            candidate_worker_ids=("w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"),
            comm=comm,
        )
        self.assertEqual(report.job_id, "test-job-123")
        self.assertEqual(report.required_workers, 8)
        self.assertEqual(len(report.candidate_worker_ids), 8)
        self.assertEqual(report.comm.ascii, "test ascii")

    def test_default_optional_fields(self) -> None:
        comm = CommPatternVisualization(
            ascii="test",
            mermaid="test",
            dot="test",
        )
        report = PreflightReport(
            job_id="job",
            required_workers=4,
            candidate_worker_ids=("a", "b", "c", "d"),
            comm=comm,
        )
        self.assertIsNone(report.mesh_topology)
        self.assertEqual(report.graphviz_dot, "")

    def test_with_mesh_topology(self) -> None:
        comm = CommPatternVisualization(
            ascii="ascii",
            mermaid="mermaid",
            dot="dot",
        )
        mesh = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 10.0], [10.0, float("inf")]],
            latency_matrix=[[0.0, 1.0], [1.0, 0.0]],
            worker_info={"w0": {"region": "us-east"}},
        )
        report = PreflightReport(
            job_id="job-mesh",
            required_workers=2,
            candidate_worker_ids=("w0", "w1"),
            comm=comm,
            mesh_topology=mesh,
            graphviz_dot="digraph { A -> B }",
        )
        self.assertIsNotNone(report.mesh_topology)
        self.assertEqual(report.mesh_topology.participant_ids, ["w0", "w1"])
        self.assertIn("digraph", report.graphviz_dot)

    def test_frozen(self) -> None:
        comm = CommPatternVisualization(
            ascii="a",
            mermaid="m",
            dot="d",
        )
        report = PreflightReport(
            job_id="j",
            required_workers=1,
            candidate_worker_ids=("w0",),
            comm=comm,
        )
        with self.assertRaises(AttributeError):
            report.job_id = "modified"  # type: ignore[misc]

    def test_to_dict_basic(self) -> None:
        comm = CommPatternVisualization(
            ascii="ascii content",
            mermaid="mermaid content",
            dot="dot content",
        )
        report = PreflightReport(
            job_id="test-job",
            required_workers=4,
            candidate_worker_ids=("w0", "w1", "w2", "w3"),
            comm=comm,
        )
        d = report.to_dict()

        self.assertEqual(d["job_id"], "test-job")
        self.assertEqual(d["required_workers"], 4)
        self.assertEqual(d["candidate_worker_ids"], ["w0", "w1", "w2", "w3"])
        self.assertEqual(d["comm"]["ascii"], "ascii content")
        self.assertEqual(d["comm"]["mermaid"], "mermaid content")
        self.assertEqual(d["comm"]["dot"], "dot content")
        # Optional fields not included when None/empty
        self.assertNotIn("mesh_topology", d)
        self.assertNotIn("graphviz_dot", d)

    def test_to_dict_with_mesh_topology(self) -> None:
        comm = CommPatternVisualization(
            ascii="a",
            mermaid="m",
            dot="d",
        )
        mesh = MeshTopologySnapshot(
            participant_ids=["w0", "w1"],
            bandwidth_matrix=[[float("inf"), 25.0], [25.0, float("inf")]],
            latency_matrix=[[0.0, 1.5], [1.5, 0.0]],
            worker_info={"w0": {"region": "us-west", "gpu_type": "A100"}},
        )
        report = PreflightReport(
            job_id="job",
            required_workers=2,
            candidate_worker_ids=("w0", "w1"),
            comm=comm,
            mesh_topology=mesh,
        )
        d = report.to_dict()

        self.assertIn("mesh_topology", d)
        mt = d["mesh_topology"]
        self.assertEqual(mt["participant_ids"], ["w0", "w1"])
        self.assertEqual(len(mt["bandwidth_matrix"]), 2)
        self.assertEqual(len(mt["latency_matrix"]), 2)
        self.assertEqual(mt["worker_info"]["w0"]["region"], "us-west")

    def test_to_dict_with_graphviz_dot(self) -> None:
        comm = CommPatternVisualization(
            ascii="a",
            mermaid="m",
            dot="d",
        )
        report = PreflightReport(
            job_id="job",
            required_workers=1,
            candidate_worker_ids=("w0",),
            comm=comm,
            graphviz_dot="digraph G { A -> B }",
        )
        d = report.to_dict()

        self.assertIn("graphviz_dot", d)
        self.assertEqual(d["graphviz_dot"], "digraph G { A -> B }")

    def test_to_dict_full(self) -> None:
        comm = CommPatternVisualization(
            ascii="full ascii",
            mermaid="full mermaid",
            dot="full dot",
        )
        mesh = MeshTopologySnapshot(
            participant_ids=["w0", "w1", "w2"],
            bandwidth_matrix=[
                [float("inf"), 10.0, 8.0],
                [10.0, float("inf"), 12.0],
                [8.0, 12.0, float("inf")],
            ],
            latency_matrix=[[0.0, 1.0, 2.0], [1.0, 0.0, 1.5], [2.0, 1.5, 0.0]],
        )
        report = PreflightReport(
            job_id="full-job",
            required_workers=3,
            candidate_worker_ids=("w0", "w1", "w2"),
            comm=comm,
            mesh_topology=mesh,
            graphviz_dot="digraph full { ... }",
        )
        d = report.to_dict()

        # All fields present
        self.assertEqual(d["job_id"], "full-job")
        self.assertEqual(d["required_workers"], 3)
        self.assertEqual(len(d["candidate_worker_ids"]), 3)
        self.assertIn("comm", d)
        self.assertIn("mesh_topology", d)
        self.assertIn("graphviz_dot", d)


if __name__ == "__main__":
    absltest.main()
