"""L1: partial and loop inductance oracles."""

import itertools
import math

import numpy as np
import pytest

from pi_oracles.constants import MU0
from pi_oracles.inductance import (
    bar_mutual_inductance,
    bar_self_inductance,
    busbar_inductance_per_length,
    filament_mutual_inductance,
    grover_aligned_filaments,
    grover_rectangular_loop,
    rectangular_loop_inductance,
    round_wire_self_partial,
    strip_pair_inductance_per_length,
)

UNIT_CUBE_GOLDEN = 1.8823126443896598e-10  # H, 1 mm cube


def test_unit_cube_self_inductance_golden():
    assert bar_self_inductance(1e-3, 1e-3, 1e-3) == pytest.approx(UNIT_CUBE_GOLDEN, rel=1e-12)


def test_self_inductance_scales_with_size():
    assert bar_self_inductance(2.0, 2.0, 2.0) == pytest.approx(2000 * UNIT_CUBE_GOLDEN, rel=1e-12)


def _gauss_box_pair(bar1, bar2, n=6):
    """Sixfold Gauss-Legendre quadrature of mu0/(4 pi A1 A2) int int 1/|r - r'|."""
    xg, wg = np.polynomial.legendre.leggauss(n)

    def nodes(lo, hi):
        return (hi - lo) / 2 * xg + (hi + lo) / 2, (hi - lo) / 2 * wg

    p1 = [nodes(*bar1[i]) for i in range(3)]
    p2 = [nodes(*bar2[i]) for i in range(3)]
    g1 = np.meshgrid(*[p[0] for p in p1], indexing="ij")
    w1 = np.einsum("i,j,k->ijk", *[p[1] for p in p1]).ravel()
    g2 = np.meshgrid(*[p[0] for p in p2], indexing="ij")
    w2 = np.einsum("i,j,k->ijk", *[p[1] for p in p2]).ravel()
    r1 = np.stack([g.ravel() for g in g1], 1)
    r2 = np.stack([g.ravel() for g in g2], 1)
    dist = np.linalg.norm(r1[:, None, :] - r2[None, :, :], axis=2)
    total = w1 @ (1 / dist) @ w2
    a1 = (bar1[1][1] - bar1[1][0]) * (bar1[2][1] - bar1[2][0])
    a2 = (bar2[1][1] - bar2[1][0]) * (bar2[2][1] - bar2[2][0])
    return MU0 / (4 * math.pi * a1 * a2) * total


@pytest.mark.parametrize(
    "bar2",
    [
        ((0.0, 2e-3), (3e-3, 4e-3), (0.0, 0.5e-3)),
        ((1e-3, 4e-3), (-1e-3, -0.2e-3), (2e-3, 2.5e-3)),
    ],
)
def test_bar_mutual_against_direct_quadrature(bar2):
    bar1 = ((0.0, 2e-3), (0.0, 1e-3), (0.0, 0.5e-3))
    assert bar_mutual_inductance(bar1, bar2) == pytest.approx(_gauss_box_pair(bar1, bar2), rel=1e-6)


def test_bar_mutual_is_symmetric():
    bar1 = ((0.0, 2e-3), (0.0, 1e-3), (0.0, 0.5e-3))
    bar2 = ((1e-3, 4e-3), (-1e-3, -0.2e-3), (2e-3, 2.5e-3))
    assert bar_mutual_inductance(bar1, bar2) == pytest.approx(bar_mutual_inductance(bar2, bar1), rel=1e-12)


def test_bar_mutual_against_filament_quadrature_over_cross_sections():
    """The filament formula integrated over both cross-sections (Gauss)."""
    length = 10e-3
    bar1 = ((0.0, length), (0.0, 0.2e-3), (0.0, 0.1e-3))
    bar2 = ((0.0, length), (1.0e-3, 1.2e-3), (0.0, 0.1e-3))
    xg, wg = np.polynomial.legendre.leggauss(6)
    total = 0.0
    for (y1, wy1), (z1, wz1), (y2, wy2), (z2, wz2) in itertools.product(
        zip(0.1e-3 * (xg + 1), wg / 2), zip(0.05e-3 * (xg + 1), wg / 2), zip(1.1e-3 + 0.1e-3 * xg, wg / 2), zip(0.05e-3 * (xg + 1), wg / 2)
    ):
        d = math.hypot(y1 - y2, z1 - z2)
        total += wy1 * wz1 * wy2 * wz2 * filament_mutual_inductance(d, (0.0, length), (0.0, length))
    assert bar_mutual_inductance(bar1, bar2) == pytest.approx(total, rel=1e-6)


def test_long_bar_matches_ruehli_grover_approximation():
    length, w, t = 0.05, 0.5e-3, 0.5e-3
    approx = MU0 * length / (2 * math.pi) * (math.log(2 * length / (w + t)) + 0.5 + 0.2235 * (w + t) / length)
    assert bar_self_inductance(length, w, t) == pytest.approx(approx, rel=2e-3)


@pytest.mark.parametrize("length,d", [(1e-2, 1e-3), (1e-3, 1e-2), (0.37, 0.0021)])
def test_general_filament_formula_equals_grover_aligned(length, d):
    general = filament_mutual_inductance(d, (0.0, length), (0.0, length))
    assert general == pytest.approx(grover_aligned_filaments(length, d), rel=1e-12)


def test_filament_formula_reciprocity_and_additivity():
    d = 1e-3
    m = filament_mutual_inductance(d, (0.0, 4e-3), (1e-3, 7e-3))
    assert m == pytest.approx(filament_mutual_inductance(d, (1e-3, 7e-3), (0.0, 4e-3)), rel=1e-14)
    split = filament_mutual_inductance(d, (0.0, 4e-3), (1e-3, 3e-3)) + filament_mutual_inductance(d, (0.0, 4e-3), (3e-3, 7e-3))
    assert m == pytest.approx(split, rel=1e-12)


def test_round_wire_long_limit():
    length, r = 1.0, 1e-3
    lp = round_wire_self_partial(length, r, internal=False)
    asymptotic = MU0 * length / (2 * math.pi) * (math.log(2 * length / r) - 1 + r / length)
    assert lp == pytest.approx(asymptotic, rel=1e-6)


@pytest.mark.parametrize("a,b,r", [(0.1, 0.05, 0.5e-3), (0.02, 0.02, 0.1e-3)])
def test_rectangular_loop_partial_sum_matches_grover(a, b, r):
    exact = rectangular_loop_inductance(a, b, r)
    assert exact == pytest.approx(grover_rectangular_loop(a, b, r), rel=5 * r / min(a, b))


def test_square_loop_reference_value():
    """Square loop, 10 cm sides, 1 mm wire radius, external part: (2 mu0 a / pi)(ln(a/r) - 0.774)."""
    a, r = 0.1, 1e-3
    textbook = 2 * MU0 * a / math.pi * (math.log(a / r) - 0.774)
    assert grover_rectangular_loop(a, a, r, internal=False) == pytest.approx(textbook, rel=1e-4)


def test_busbar_limits():
    assert busbar_inductance_per_length(20e-3, 1e-3) == pytest.approx(MU0 / 20, rel=1e-15)
    for ratio in (100.0, 1000.0, 1e5):
        lp = strip_pair_inductance_per_length(ratio * 1e-3, 1e-3)
        assert lp / busbar_inductance_per_length(ratio * 1e-3, 1e-3) == pytest.approx(1.0, abs=2 * math.log(ratio) / ratio)
    assert strip_pair_inductance_per_length(20e-3, 1e-3) < busbar_inductance_per_length(20e-3, 1e-3)


def test_strip_pair_against_gmd_quadrature():
    w, d = 5e-3, 1e-3
    xg, wg = np.polynomial.legendre.leggauss(400)
    x = w / 2 * (xg + 1)
    wt = wg * w / 2
    dx = x[:, None] - x[None, :]
    ln12 = (wt @ (0.5 * np.log(dx**2 + d**2)) @ wt) / w**2
    ln11 = math.log(w) - 1.5
    assert strip_pair_inductance_per_length(w, d) == pytest.approx(MU0 / math.pi * (ln12 - ln11), rel=1e-8)
