"""Cloud control plane for disTensor marketplace.

This module provides production cloud services including:
- Persistent storage (Postgres + Redis)
- Multi-tenant authentication
- Worker registry and allocation
- Usage tracking and accounting
- HTTP API for dashboards

Relationship to disTensor Hub:
    The cloud control plane is the HTTP-facing service for dashboards,
    allocations, and billing. It does not accept worker registration or
    heartbeats; those are handled exclusively by the hub gRPC services.
    Cloud services read worker state persisted by the hub in Redis and
    Postgres, keeping the hub as the single source of truth.
"""

from distensor.cloud.config import CloudConfig

__all__ = ["CloudConfig"]
