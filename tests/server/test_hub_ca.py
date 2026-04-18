"""Tests for distensor_server.hub_ca — hub CA auto-fetch."""

from __future__ import annotations

import os
from unittest import mock

import pytest
from distensor_server.hub_ca import HubCAFetchError, fetch_hub_ca_if_configured

_VALID_PEM = (
    b"-----BEGIN CERTIFICATE-----\n"
    b"MIIBhTCCASugAwIBAgIUfake\n"
    b"-----END CERTIFICATE-----\n"
)


@pytest.fixture(autouse=True)
def _clean_env(tmp_path, monkeypatch):
    """Isolate env vars and force CA writes into a tmp path."""
    for key in (
        "DISTENSOR_HUB_CA_URL",
        "DISTENSOR_HUB_TLS_CA",
        "DISTENSOR_HUB_TLS",
        "DISTENSOR_HUB_CA_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DISTENSOR_HUB_CA_PATH", str(tmp_path / "hub-ca.pem"))


def _mock_urlopen(body: bytes):
    resp = mock.MagicMock()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.read.return_value = body
    return mock.patch("urllib.request.urlopen", return_value=resp)


def test_noop_when_url_not_set():
    assert fetch_hub_ca_if_configured() is None
    assert "DISTENSOR_HUB_TLS_CA" not in os.environ


def test_noop_when_tls_ca_already_set(monkeypatch):
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    monkeypatch.setenv("DISTENSOR_HUB_TLS_CA", "/pre/existing.pem")
    with _mock_urlopen(_VALID_PEM) as urlopen:
        assert fetch_hub_ca_if_configured() is None
        urlopen.assert_not_called()
    assert os.environ["DISTENSOR_HUB_TLS_CA"] == "/pre/existing.pem"


def test_fetches_and_exports_env(monkeypatch, tmp_path):
    dest = tmp_path / "hub-ca.pem"
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    monkeypatch.setenv("DISTENSOR_HUB_CA_PATH", str(dest))
    with _mock_urlopen(_VALID_PEM):
        result = fetch_hub_ca_if_configured()
    assert result == dest
    assert dest.read_bytes() == _VALID_PEM
    assert os.environ["DISTENSOR_HUB_TLS_CA"] == str(dest)
    assert os.environ["DISTENSOR_HUB_TLS"] == "1"


def test_preserves_explicit_tls_flag(monkeypatch):
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    monkeypatch.setenv("DISTENSOR_HUB_TLS", "0")
    with _mock_urlopen(_VALID_PEM):
        fetch_hub_ca_if_configured()
    assert os.environ["DISTENSOR_HUB_TLS"] == "0"


def test_raises_on_fetch_failure(monkeypatch):
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    with (
        mock.patch("urllib.request.urlopen", side_effect=OSError("boom")),
        pytest.raises(HubCAFetchError, match="Failed to fetch hub CA"),
    ):
        fetch_hub_ca_if_configured()
    assert "DISTENSOR_HUB_TLS_CA" not in os.environ


def test_raises_on_non_pem_response(monkeypatch):
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    with (
        _mock_urlopen(b"<html>not a cert</html>"),
        pytest.raises(HubCAFetchError, match="not a PEM certificate"),
    ):
        fetch_hub_ca_if_configured()
    assert "DISTENSOR_HUB_TLS_CA" not in os.environ


def test_creates_parent_directory(monkeypatch, tmp_path):
    dest = tmp_path / "nested" / "dir" / "hub-ca.pem"
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "https://example/ca.pem")
    monkeypatch.setenv("DISTENSOR_HUB_CA_PATH", str(dest))
    with _mock_urlopen(_VALID_PEM):
        fetch_hub_ca_if_configured()
    assert dest.exists()


def test_empty_url_is_noop(monkeypatch):
    monkeypatch.setenv("DISTENSOR_HUB_CA_URL", "   ")
    assert fetch_hub_ca_if_configured() is None
