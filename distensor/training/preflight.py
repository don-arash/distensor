"""Preflight (dry-run) reporting for distributed training jobs.

Preflight is a control-plane step that validates cluster capacity and renders
expected communication patterns before committing to a topology assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from distensor.mesh.visualization import MeshTopologySnapshot
    from distensor.sync.visualization import CommPatternVisualization


@dataclass(frozen=True)
class PreflightReport:
    """Result of a preflight/dry-run validation.

    Attributes:
        job_id: Job identifier (existing or generated).
        required_workers: Number of workers required by the parallel config.
        candidate_worker_ids: Deterministically selected candidate workers (unassigned).
        comm: Rendered communication-pattern visualizations.
        mesh_topology: Measured network topology snapshot (if requested).
        graphviz_dot: Mesh-based Graphviz DOT visualization (if topology measured).

    Example:
        >>> from distensor.training.preflight import PreflightReport
        >>> report = PreflightReport(
        ...     job_id="job-1",
        ...     required_workers=2,
        ...     candidate_worker_ids=("w1", "w2"),
        ...     comm=comm_visualization,
        ... )
        >>> report.required_workers
        2
    """

    job_id: str
    required_workers: int
    candidate_worker_ids: tuple[str, ...]
    comm: CommPatternVisualization
    mesh_topology: MeshTopologySnapshot | None = None
    graphviz_dot: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict.

        Example:
            >>> from distensor.training.preflight import PreflightReport
            >>> report = PreflightReport(
            ...     job_id="job-1",
            ...     required_workers=1,
            ...     candidate_worker_ids=("w1",),
            ...     comm=comm_visualization,
            ... )
            >>> "job_id" in report.to_dict()
            True
        """
        result: dict[str, Any] = {
            "job_id": self.job_id,
            "required_workers": self.required_workers,
            "candidate_worker_ids": list(self.candidate_worker_ids),
            "comm": {
                "ascii": self.comm.ascii,
                "mermaid": self.comm.mermaid,
                "dot": self.comm.dot,
            },
        }
        if self.mesh_topology is not None:
            result["mesh_topology"] = {
                "participant_ids": self.mesh_topology.participant_ids,
                "bandwidth_matrix": self.mesh_topology.bandwidth_matrix,
                "latency_matrix": self.mesh_topology.latency_matrix,
                "worker_info": self.mesh_topology.worker_info,
            }
        if self.graphviz_dot:
            result["graphviz_dot"] = self.graphviz_dot
        return result
