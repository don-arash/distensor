"""Background loop that recomputes daily rollups every hour.

Runs as an asyncio task spawned from the FastAPI lifespan. Wakes once an
hour, opens its own short-lived DB session (so it doesn't conflict with
request-scoped sessions), and calls ``RollupService.run_periodic``.

Errors are logged and swallowed so a transient DB failure doesn't take
down the loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from distensor.cloud.api.deps import get_redis
from distensor.cloud.db.base import get_session_factory
from distensor.cloud.services.rollup import RollupService

if TYPE_CHECKING:
    from distensor.cloud.config import CloudConfig

logger = logging.getLogger(__name__)

ROLLUP_INTERVAL_SECONDS = 3600


async def rollup_loop(config: CloudConfig) -> None:
    """Run rollup ticks forever, sleeping ROLLUP_INTERVAL_SECONDS between."""
    while True:
        try:
            await asyncio.to_thread(_tick, config)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Rollup tick failed; will retry next interval")
        try:
            await asyncio.sleep(ROLLUP_INTERVAL_SECONDS)
        except asyncio.CancelledError:
            raise


def _tick(config: CloudConfig) -> None:
    """One synchronous rollup tick, run on a worker thread."""
    factory = get_session_factory(config)
    session = factory()
    try:
        svc = RollupService(session)
        result = svc.run_periodic(get_redis())
        session.commit()
        logger.info("Rollup tick complete: %s", result)
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
