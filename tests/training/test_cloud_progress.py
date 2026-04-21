"""Tests for CloudProgressCallback — verifies it POSTs the right payload."""

from __future__ import annotations

import httpx

from distensor.training.cloud_progress import CloudProgressCallback
from distensor.training.hooks import TrainingState
from distensor.training.trainer import StepResult


class _Recorder:
    def __init__(self):
        self.calls = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            {
                "method": request.method,
                "url": str(request.url),
                "json": request.content.decode(),
            }
        )
        return httpx.Response(200, json={"id": "r1", "current_step": 5})


def _cb(recorder: _Recorder) -> CloudProgressCallback:
    transport = httpx.MockTransport(recorder.handle)
    client = httpx.Client(
        transport=transport, base_url="https://api.example/api/v1", timeout=5.0
    )
    return CloudProgressCallback(run_id="r1", api_key="dt_u_x", _client=client)


def test_callback_posts_on_step_end():
    rec = _Recorder()
    cb = _cb(rec)

    cb.on_step_end(
        trainer=None,  # unused
        state=TrainingState(step=5),
        result=StepResult(loss=0.5, grad_norm=0.1, step=5),
    )

    assert len(rec.calls) == 1
    call = rec.calls[0]
    assert call["method"] == "PATCH"
    assert call["url"].endswith("/runs/r1/progress")
    assert '"step":5' in call["json"].replace(" ", "")
    assert '"loss":0.5' in call["json"].replace(" ", "")


def test_callback_swallows_transport_errors():
    """Trainer must not crash if the cloud API is unreachable."""

    def _boom(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    transport = httpx.MockTransport(_boom)
    client = httpx.Client(
        transport=transport, base_url="https://api.example/api/v1", timeout=0.1
    )
    cb = CloudProgressCallback(run_id="r1", api_key="dt_u_x", _client=client)

    # Must not raise
    cb.on_step_end(None, TrainingState(step=1), StepResult(loss=1.0, step=1))
