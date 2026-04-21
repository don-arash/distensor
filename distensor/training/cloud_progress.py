"""Cloud progress reporter.

A ``TrainingCallback`` that POSTs per-step progress to the cloud control
plane's ``PATCH /runs/{id}/progress`` endpoint. Best-effort: any transport
error is logged and swallowed so a flaky cloud connection does not abort
training.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import httpx

from distensor.training.hooks import TrainingCallback

if TYPE_CHECKING:
    from distensor.training.hooks import TrainingState
    from distensor.training.trainer import StepResult, Trainer

logger = logging.getLogger(__name__)


_DEFAULT_API_URL = "https://api.distensor.com/api/v1"
_API_URL_ENV = "DISTENSOR_CLOUD_API_URL"
_API_KEY_ENV = "DISTENSOR_API_KEY"


class CloudProgressCallback(TrainingCallback):
    """POST step progress to the cloud API on each ``on_step_end``.

    Args:
        run_id: The cloud run identifier to report progress against.
        api_key: Distensor API key. If omitted, reads ``DISTENSOR_API_KEY``.
        base_url: Cloud API base URL. If omitted, reads
            ``DISTENSOR_CLOUD_API_URL`` or falls back to
            ``https://api.distensor.com/api/v1``.
        flops_per_step: Optional FLOPs per step to include in the ledger event.
        worker_id: Optional worker id attribution for the ledger event.

    Raises:
        ValueError: If no API key is provided and ``DISTENSOR_API_KEY`` is
            not set in the environment.
    """

    def __init__(
        self,
        run_id: str,
        api_key: str | None = None,
        base_url: str | None = None,
        flops_per_step: int | None = None,
        worker_id: str | None = None,
        *,
        _client: httpx.Client | None = None,
    ) -> None:
        key = api_key or os.environ.get(_API_KEY_ENV)
        if not key:
            raise ValueError(
                f"CloudProgressCallback requires an API key (arg or {_API_KEY_ENV} env var)"
            )
        url = base_url or os.environ.get(_API_URL_ENV) or _DEFAULT_API_URL
        self._run_id = run_id
        self._flops_per_step = flops_per_step
        self._worker_id = worker_id
        self._client = _client or httpx.Client(
            base_url=url,
            timeout=httpx.Timeout(5.0, connect=2.0),
            headers={"Authorization": f"Bearer {key}"},
        )

    def on_step_end(
        self,
        trainer: Trainer | None,  # noqa: ARG002 — base class contract
        state: TrainingState,
        result: StepResult,
    ) -> None:
        """Report the completed step to the cloud API. Errors are swallowed."""
        payload = {
            "step": state.step,
            "loss": result.loss,
            "grad_norm": getattr(result, "grad_norm", None),
            "flops": self._flops_per_step,
            "worker_id": self._worker_id,
        }
        try:
            self._client.patch(f"/runs/{self._run_id}/progress", json=payload)
        except httpx.HTTPError as exc:
            logger.warning("cloud progress report failed: %s", exc)

    def close(self) -> None:
        """Close the underlying HTTP client.

        Not part of the ``TrainingCallback`` base contract, but provided so
        callers can release the connection pool deterministically.
        """
        self._client.close()
