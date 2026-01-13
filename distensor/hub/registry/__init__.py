"""Hub registries for nodes, jobs, and topology.

This module provides both interface definitions and implementations:
- Interfaces: NodeRegistryInterface, RunRegistryInterface
- In-memory implementations: NodeRegistry (InMemoryNodeRegistry), JobRegistry
- Postgres implementations: Available in distensor.cloud.registry
"""

from distensor.hub.registry.base import NodeRegistryInterface, RunRegistryInterface
from distensor.hub.registry.jobs import JobRecord, JobRegistry, JobState
from distensor.hub.registry.nodes import NodeRegistry
from distensor.hub.registry.topology import (
    NodePosition,
    TopologyAssignment,
    TopologyRegistry,
)

# Alias for clarity
InMemoryNodeRegistry = NodeRegistry
InMemoryRunRegistry = JobRegistry

__all__ = [
    "InMemoryNodeRegistry",
    "InMemoryRunRegistry",
    "JobRecord",
    "JobRegistry",
    "JobState",
    # Topology
    "NodePosition",
    # In-memory implementations
    "NodeRegistry",
    # Interfaces
    "NodeRegistryInterface",
    "RunRegistryInterface",
    "TopologyAssignment",
    "TopologyRegistry",
]
