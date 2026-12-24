"""L1: thermal conduction and lumped-circuit oracles."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import k0

from pi_oracles.circuits import (
    DampedCosine,
    damped_resonance_integrals,
    parallel_rlc_impedance,
    parallel_rlc_impulse,
    series_rlc_impedance,
    worst_case_excursion,
)
from pi_oracles.thermal import (
    disk_source_on_plate,
    lumped_rc_temperature,
    slab_temperature,
    uniform_plate_temperature,
)

# ---------------------------------------------------------------- thermal


def test_slab_fixed_temperatures_is_linear():
    x = np.linspace(0, 2e-3, 5)
    t = slab_temperature(x, 2e-3, 0.3, left=("T", 80.0), right=("T", 20.0))
    np.testing.assert_allclose(t, 80 - 60 * x / 2e-3, rtol=1e-12)


def test_slab_with_generation_peak():
    length, k, q = 1.6e-3, 0.3, 2e8
    t = slab_temperature(np.array([length / 2]), length, k, q, ("T", 25.0), ("T", 25.0))
    assert t[0] == pytest.approx(25 + q * length**2 / (8 * k), rel=1e-12)


def test_slab_convection_series_resistance_and_balance():
    length, k, h1, h2 = 1.6e-3, 0.3, 10.0, 25.0
    flux = (100.0 - 20.0) / (1 / h1 + length / k + 1 / h2)
    t = slab_temperature(np.array([0.0, length]), length, k, 0.0, ("h", h1, 100.0), ("h", h2, 20.0))
    assert h1 * (100.0 - t[0]) == pytest.approx(flux, rel=1e-12)
    assert h2 * (t[1] - 20.0) == pytest.approx(flux, rel=1e-12)
    q = 5e6
    t = slab_temperature(np.array([0.0, length]), length, k, q, ("h", h1, 30.0), ("h", h2, 30.0))
    assert h1 * (t[0] - 30.0) + h2 * (t[1] - 30.0) == pytest.approx(q * length, rel=1e-12)


def test_slab_large_h_tends_to_fixed():
    x = np.linspace(0, 1e-3, 4)
    fixed = slab_temperature(x, 1e-3, 1.0, 1e7, ("T", 40.0), ("T", 10.0))
    conv = slab_temperature(x, 1e-3, 1.0, 1e7, ("h", 1e12, 40.0), ("h", 1e12, 10.0))
    np.testing.assert_allclose(conv, fixed, rtol=1e-8)


def test_uniform_plate():
    assert uniform_plate_temperature(500.0, 10.0, 15.0, 25.0) == pytest.approx(45.0, rel=1e-15)


DISK = dict(power=1.0, radius=2e-3, k=50.0, thickness=1.6e-3, h_total=20.0)


def test_disk_source_continuity_and_energy_balance():
    r0 = DISK["radius"]
    t = disk_source_on_plate(np.array([r0 * (1 - 1e-9), r0 * (1 + 1e-9)]), **DISK)
    assert t[0] == pytest.approx(t[1], rel=1e-7)
    m = math.sqrt(DISK["h_total"] / (DISK["k"] * DISK["thickness"]))

    def flux(r):
        return DISK["h_total"] * float(disk_source_on_plate(np.array([r]), **DISK)[0]) * 2 * math.pi * r

    inner = quad(flux, 0, r0, epsabs=0, epsrel=1e-12)[0]
    outer = quad(flux, r0, 60 / m, epsabs=0, epsrel=1e-12, limit=200)[0]
    assert inner + outer == pytest.approx(DISK["power"], rel=1e-9)


def test_disk_source_satisfies_fin_equation():
    """k t (T'' + T'/r) - H T = -q'' by finite differences, inside and outside the disk."""
    kt = DISK["k"] * DISK["thickness"]
    qpp = DISK["power"] / (math.pi * DISK["radius"] ** 2)
    for r, src in ((1e-3, qpp), (5e-3, 0.0), (40e-3, 0.0)):
        h = r * 1e-3
        tm, t0, tp = disk_source_on_plate(np.array([r - h, r, r + h]), **DISK)
        lap = (tp - 2 * t0 + tm) / h**2 + (tp - tm) / (2 * h * r)
        resid = kt * lap - DISK["h_total"] * t0 + src
        assert abs(resid) < 1e-5 * max(qpp, DISK["h_total"] * t0)


def test_disk_source_point_limit():
    m = math.sqrt(DISK["h_total"] / (DISK["k"] * DISK["thickness"]))
    small = dict(DISK, radius=1e-5)
    r = np.array([0.01, 0.05])
    point = DISK["power"] / (2 * math.pi * DISK["k"] * DISK["thickness"]) * k0(m * r)
    np.testing.assert_allclose(disk_source_on_plate(r, **small), point, rtol=1e-6)


def test_lumped_rc_curve():
    r, c, p = 12.0, 3.0, 2.0
    assert lumped_rc_temperature(0.0, 80.0, 25.0, r, c, p) == pytest.approx(80.0, rel=1e-15)
    assert lumped_rc_temperature(1e6, 80.0, 25.0, r, c, p) == pytest.approx(25.0 + p * r, rel=1e-12)
    dt = 1e-6
    slope = (lumped_rc_temperature(dt, 80.0, 25.0, r, c, p) - 80.0) / dt
    assert slope == pytest.approx((p - (80.0 - 25.0) / r) / c, rel=1e-5)
    tau = lumped_rc_temperature(r * c, 80.0, 25.0, r, c)
    assert (tau - 25.0) / 55.0 == pytest.approx(math.exp(-1), rel=1e-12)


# ---------------------------------------------------------------- circuits


def test_series_and_parallel_rlc_at_resonance():
    r, l, c = 0.01, 1e-9, 1e-6
    f0 = 1 / (2 * math.pi * math.sqrt(l * c))
    assert series_rlc_impedance(f0, r, l, c) == pytest.approx(r, abs=1e-12)
    assert parallel_rlc_impedance(f0, 5.0, l, c) == pytest.approx(5.0, rel=1e-12)
    assert series_rlc_impedance(1e6, r, l, math.inf) == pytest.approx(r + 2j * math.pi * 1e6 * l, rel=1e-15)
    f = np.array([1e3, 1e9])
    z_low, z_high = series_rlc_impedance(f, r, l, c)
    assert abs(z_low) == pytest.approx(1 / (2 * math.pi * 1e3 * c), rel=1e-4)
    assert abs(z_high) == pytest.approx(2 * math.pi * 1e9 * l, rel=1e-3)


def test_parallel_rlc_impulse_is_the_impedance():
    r, l, c = 2.0, 1e-9, 1e-6
    h = parallel_rlc_impulse(r, l, c)
    f = np.array([1e5, 5.03e6, 3e7])
    np.testing.assert_allclose(h.laplace(2j * np.pi * f), parallel_rlc_impedance(f, r, l, c), rtol=1e-12)


def _quad_by_zeros(h: DampedCosine, fn):
    """Integrate fn(h(t)) over [0, ~60 time constants], split at the exact zeros of h."""
    t_end = 60 / h.alpha
    n0 = math.ceil((h.phi - math.pi / 2) / math.pi)
    zeros = [(math.pi / 2 + n * math.pi - h.phi) / h.omega for n in range(n0, n0 + int(t_end * h.omega / math.pi) + 2)]
    edges = [0.0] + [z for z in zeros if 0 < z < t_end] + [t_end]
    return sum(quad(lambda t: fn(h(t)), a, b, epsabs=0, epsrel=1e-13)[0] for a, b in zip(edges[:-1], edges[1:]))


CASES = [
    DampedCosine(2.0, 1e6, 2 * math.pi * 1e7, -math.pi / 2),
    DampedCosine(1.5, 3e6, 1e7, 0.7),
    DampedCosine(1.0, 1e5, 1e6, 2.5),
    DampedCosine(1.0, 2e5, 1e6, 0.0),
]


@pytest.mark.parametrize("h", CASES)
def test_resonance_integrals_against_quadrature(h):
    z0, pos, neg, total = damped_resonance_integrals(h)
    assert z0 == pytest.approx(_quad_by_zeros(h, lambda v: v), rel=1e-9, abs=1e-9 * total)
    assert pos == pytest.approx(_quad_by_zeros(h, lambda v: max(v, 0.0)), rel=1e-9)
    assert neg == pytest.approx(_quad_by_zeros(h, lambda v: max(-v, 0.0)), rel=1e-9)
    assert z0 == pytest.approx(float(h.laplace(0.0)), rel=1e-12, abs=1e-15 * total)


def test_sine_response_coth_form():
    r, a, w = 3.0, 4e5, 2 * math.pi * 2e6
    h = DampedCosine(r, a, w, -math.pi / 2)
    _, _, _, total = damped_resonance_integrals(h)
    assert total == pytest.approx(r * w / (a * a + w * w) / math.tanh(math.pi * a / (2 * w)), rel=1e-12)


def test_worst_case_parallel_rlc():
    r, l, c = 0.5, 1e-9, 10e-6
    h = parallel_rlc_impulse(r, l, c)
    droop, rise, p2p = worst_case_excursion(h, 0.2, 1.2)
    _, pos, neg, total = damped_resonance_integrals(h)
    assert droop == pytest.approx(1.0 * pos, rel=1e-12)  # Z(0) = 0 for a parallel R-L-C
    assert rise == pytest.approx(-1.0 * neg, rel=1e-12)
    assert p2p == pytest.approx(droop - rise, rel=1e-12)
    assert p2p == pytest.approx(total, rel=1e-12)


def test_worst_case_waveform_reproduces_droop():
    """Reverse-pulse current (i_max where h(T - t) > 0) convolved with h gives the predicted droop."""
    h = DampedCosine(1.0, 2e5, 2 * math.pi * 1e6, 0.4)
    i_min, i_max = 0.5, 2.0
    droop, _, _ = worst_case_excursion(h, i_min, i_max)
    t_end = 60 / h.alpha
    n = 2_000_000
    tau = np.linspace(0, t_end, n + 1)
    hv = h(tau)
    current = np.where(hv > 0, i_max, i_min)  # i(T - tau)
    v = np.trapezoid(hv * current, tau)
    assert v == pytest.approx(droop, rel=1e-6)
