"""FastAPI application factory for disTensor cloud API."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from distensor.cloud.api.deps import init_dependencies, shutdown_dependencies
from distensor.cloud.api.rollup_loop import rollup_loop
from distensor.cloud.api.routers import (
    admin,
    allocations,
    auth,
    install,
    oauth,
    runs,
    usage,
    workers,
)
from distensor.cloud.api.websocket import router as websocket_router
from distensor.cloud.config import CloudConfig, CloudConfigBuilder

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    config = getattr(app.state, "config", CloudConfig())
    init_dependencies(config)

    from distensor.cloud.observability.tracing import (
        init_telemetry,
        instrument_fastapi,
        shutdown_telemetry,
    )

    init_telemetry()
    instrument_fastapi(app)

    rollup_task = asyncio.create_task(rollup_loop(config))
    app.state.rollup_task = rollup_task

    logger.info(f"disTensor Cloud API started ({config.environment})")

    yield

    # Shutdown
    rollup_task.cancel()
    try:
        await rollup_task
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Rollup task raised during shutdown")

    shutdown_dependencies()
    shutdown_telemetry()
    logger.info("disTensor Cloud API stopped")


def create_app(config: CloudConfig | None = None) -> FastAPI:
    """Create the FastAPI application.

    Args:
        config: Optional cloud configuration. If not provided, loads from
            environment variables via CloudConfigBuilder.from_env().

    Returns:
        Configured FastAPI application.
    """
    # When called by uvicorn factory mode, config is None - load from env
    config = config or CloudConfigBuilder.from_env()

    app = FastAPI(
        title="disTensor Cloud API",
        description="HTTP API for disTensor cloud dashboards and integrations",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if config.environment != "prod" else None,
        redoc_url="/redoc" if config.environment != "prod" else None,
    )

    # Store config in app state
    app.state.config = config

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if config.environment == "dev" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(auth.router, prefix="/auth", tags=["Auth"])
    app.include_router(oauth.router, prefix="/auth", tags=["OAuth"])
    app.include_router(runs.router, prefix="/runs", tags=["Runs"])
    app.include_router(workers.router, prefix="/workers", tags=["Workers"])
    app.include_router(allocations.router, prefix="/allocations", tags=["Allocations"])
    app.include_router(usage.router, prefix="/usage", tags=["Usage"])
    app.include_router(admin.router, prefix="/admin", tags=["Admin"])
    app.include_router(install.router, prefix="/install", tags=["Install"])
    app.include_router(websocket_router, prefix="/ws", tags=["WebSocket"])

    @app.get("/health")
    async def health_check() -> dict:
        """Health check endpoint."""
        return {"status": "healthy", "environment": config.environment}

    @app.get("/")
    async def root() -> dict:
        """Root endpoint."""
        return {
            "name": "disTensor Cloud API",
            "version": "1.0.0",
            "docs": "/docs" if config.environment != "prod" else None,
        }

    @app.get("/cloud")
    async def cloud_root() -> dict:
        """Public cloud API routes (non-admin)."""
        return {
            "name": "disTensor Cloud API",
            "version": "1.0.0",
            "docs": "/docs" if config.environment != "prod" else None,
            "routes": {
                "health": "/health",
                "runs": "/runs",
                "workers": "/workers",
                "allocations": "/allocations",
                "usage": "/usage",
                "websocket": "/ws",
            },
        }

    return app


def main() -> None:
    """Run the API server."""
    parser = argparse.ArgumentParser(description="disTensor Cloud API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--export-openapi", action="store_true", help="Export OpenAPI spec and exit"
    )
    args = parser.parse_args()

    config = CloudConfigBuilder.from_env()

    if args.export_openapi:
        app = create_app(config)
        print(json.dumps(app.openapi(), indent=2))
        sys.exit(0)

    import uvicorn

    uvicorn.run(
        "distensor.cloud.api.main:create_app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=True,
    )


if __name__ == "__main__":
    main()
