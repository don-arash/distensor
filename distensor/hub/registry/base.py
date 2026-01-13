"""Base registry interfaces for disTensor hub.

This module defines the Protocol interfaces that all registry implementations
must follow. This enables swapping between in-memory (dev) and Postgres (prod)
implementations without changing the service layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from distensor.hub.config import NodeInfo
    from distensor.hub.registry.jobs import JobRecord, JobState


@runtime_checkable
class NodeRegistryInterface(Protocol):
    """Interface for node registry implementations.

    Supports both in-memory (development) and persistent (production) backends.
    """

    def register(self, node_id: str, info: NodeInfo) -> None:
        """Register a new node or update existing.

        Args:
            node_id: Unique node identifier.
            info: Node information.
        """
        ...

    def unregister(self, node_id: str) -> bool:
        """Remove a node from the registry.

        Args:
            node_id: Node identifier.

        Returns:
            True if node was removed, False if not found.
        """
        ...

    def heartbeat(self, node_id: str) -> bool:
        """Update last heartbeat time for a node.

        Args:
            node_id: Node identifier.

        Returns:
            True if node exists, False otherwise.
        """
        ...

    def update_status(self, node_id: str, status: str) -> bool:
        """Update node status.

        Args:
            node_id: Node identifier.
            status: New status ("idle", "busy", "draining").

        Returns:
            True if node exists, False otherwise.
        """
        ...

    def get(self, node_id: str) -> NodeInfo | None:
        """Get node info by ID.

        Args:
            node_id: Node identifier.

        Returns:
            Node info or None if not found.
        """
        ...

    def get_all(self) -> list[NodeInfo]:
        """Get all registered nodes.

        Returns:
            List of all nodes.
        """
        ...

    def get_available(self) -> list[NodeInfo]:
        """Get nodes that are available for work.

        Returns nodes that:
        - Have recent heartbeat (not stale)
        - Are in "idle" status

        Returns:
            List of available nodes.
        """
        ...

    def get_by_backend(self, backend: str) -> list[NodeInfo]:
        """Get nodes with a specific compute backend.

        Args:
            backend: Compute backend type (e.g., "cuda", "mps", "cpu").

        Returns:
            List of matching nodes.
        """
        ...

    def count(self) -> int:
        """Get total number of registered nodes.

        Returns:
            Node count.
        """
        ...

    def count_available(self) -> int:
        """Get number of available nodes.

        Returns:
            Available node count.
        """
        ...

    def prune_stale(self) -> list[str]:
        """Remove stale nodes and return their IDs.

        Returns:
            List of pruned node IDs.
        """
        ...


@runtime_checkable
class RunRegistryInterface(Protocol):
    """Interface for run (job) registry implementations.

    Supports both in-memory (development) and persistent (production) backends.
    """

    def create(
        self,
        user_id: str = "",
        total_steps: int = 0,
        parallel_config: dict | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Create a new run record.

        Args:
            user_id: User who submitted the run.
            total_steps: Total training steps.
            parallel_config: 4D parallelism configuration.
            metadata: Additional metadata.

        Returns:
            The new run ID.
        """
        ...

    def get(self, run_id: str) -> JobRecord | None:
        """Get run record by ID.

        Args:
            run_id: Run identifier.

        Returns:
            Run record or None if not found.
        """
        ...

    def update_state(
        self,
        run_id: str,
        state: JobState,
        error_message: str = "",
    ) -> bool:
        """Update run state.

        Args:
            run_id: Run identifier.
            state: New state.
            error_message: Error message if failed.

        Returns:
            True if run exists, False otherwise.
        """
        ...

    def update_progress(self, run_id: str, current_step: int) -> bool:
        """Update run training progress.

        Args:
            run_id: Run identifier.
            current_step: Current training step.

        Returns:
            True if run exists, False otherwise.
        """
        ...

    def assign_nodes(self, run_id: str, node_ids: list[str]) -> bool:
        """Assign nodes to a run.

        Args:
            run_id: Run identifier.
            node_ids: List of node IDs.

        Returns:
            True if run exists, False otherwise.
        """
        ...

    def list_all(self, states: list[JobState] | None = None) -> list[JobRecord]:
        """List all runs, optionally filtered by state.

        Args:
            states: Optional list of states to filter by.

        Returns:
            List of run records.
        """
        ...

    def list_by_user(self, user_id: str) -> list[JobRecord]:
        """List runs for a specific user.

        Args:
            user_id: User identifier.

        Returns:
            List of run records for the user.
        """
        ...
