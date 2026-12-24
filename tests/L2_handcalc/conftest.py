"""Shared case objects for the hand-calculation stratum (built once: the corner oracle takes seconds)."""

import pytest

from pi_handcalc.ac_cases import AC_CASES
from pi_handcalc.dc_cases import DC_CASES

DC_NAMES = [make.__name__.replace("_", "-") for make in DC_CASES]
AC_NAMES = [make.__name__.replace("_", "-") for make in AC_CASES]


@pytest.fixture(scope="session")
def cases():
    built = {}
    for kind, makers in (("dc", DC_CASES), ("ac", AC_CASES)):
        for make in makers:
            case = make()
            built[case.name] = (kind, case)
    return built
