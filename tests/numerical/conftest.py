"""Session-wide fixtures for the numerical parity suite.

Auto-applies ``set_deterministic()`` before every test so no test file has
to repeat seeding boilerplate. Tolerances come from
``distensor.testing.numerical.TOLERANCES`` — keep all parity comparisons
going through ``assert_parity`` so dtype policy stays in one place.
"""

from __future__ import annotations

import pytest

from distensor.testing import set_deterministic


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    set_deterministic()
