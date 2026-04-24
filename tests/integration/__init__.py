"""gRPC-path integration tests.

These tests require a running sandbox (``make sandbox-up``) and exec the
sandbox scenarios inside the ``runner`` container via ``docker compose``.
They are excluded from the default ``make test`` suite and live here so
``make test-integration`` (and the CI ``integration`` job) can run them
independently.
"""
