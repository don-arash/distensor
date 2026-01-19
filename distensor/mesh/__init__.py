"""Mesh discovery module for querying compute resources.

This module provides APIs to:
- Query available workers and their capabilities
- Profile PyTorch models for resource estimation
- Check feasibility of parallel configurations
- Estimate training costs

Example:
    >>> import distensor as ds
    >>> ds.init(mode="sandbox", api_key="...")
    >>> mesh = ds.query_mesh()
    >>> print(f"Available workers: {mesh.available_workers}")
    >>> profile = ds.profile_model(model)
    >>> report = ds.analyze_config_feasibility(profile, config)
"""

from distensor.mesh.cost import estimate_cost
from distensor.mesh.discovery import (
    AllocatedWorker,
    AllocationConstraints,
    AllocationResult,
    TrainingAllocation,
    check_availability,
    plan_and_allocate,
    plan_parallelism,
    query_mesh,
    release_allocation,
    request_allocation,
)
from distensor.mesh.feasibility import analyze_config_feasibility
from distensor.mesh.profiling import estimate_training_memory, profile_model
from distensor.mesh.types import (
    Availability,
    AvailabilityWindow,
    CostBreakdown,
    CostEstimate,
    FeasibilityReport,
    LayerProfile,
    MeshInfo,
    ModelProfile,
)

__all__ = [
    "AllocatedWorker",
    "AllocationConstraints",
    "AllocationResult",
    "Availability",
    "AvailabilityWindow",
    "CostBreakdown",
    "CostEstimate",
    "FeasibilityReport",
    "LayerProfile",
    "MeshInfo",
    "ModelProfile",
    "TrainingAllocation",
    "analyze_config_feasibility",
    "check_availability",
    "estimate_cost",
    "estimate_training_memory",
    "plan_and_allocate",
    "plan_parallelism",
    "profile_model",
    "query_mesh",
    "release_allocation",
    "request_allocation",
]
