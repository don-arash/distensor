"""HTTP API for disTensor cloud dashboards.

This module provides FastAPI-based HTTP endpoints for:
- Trainer dashboard (runs, costs, progress)
- Provider dashboard (workers, earnings)
- Admin dashboard (operations, payouts)
"""

from distensor.cloud.api.main import create_app

__all__ = ["create_app"]
