"""Consolidated numerical-parity test suite.

Every test compares a single-device torch reference against the same
computation routed through disTensor's sharding primitives in in-process
simulation mode. Fixtures and helpers live in
:mod:`distensor.testing.numerical` — do not re-roll them here.
"""
