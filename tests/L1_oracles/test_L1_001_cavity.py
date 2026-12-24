"""L1: plane-pair cavity oracles (modal sums, resonances, via annulus)."""

import math

import numpy as np
import pytest

from pi_oracles.cavity import (
    CircularPort,
    PlanePair,
    SquarePort,
    annulus_dtn_eigenvalue,
    annulus_port_terms,
    circular_cavity_resonances,
    rect_cavity_resonances,
    rect_plane_pair_z_circular,
    rect_plane_pair_z_circular_accelerated,
    rect_plane_pair_z_square,
)
from pi_oracles.constants import C0, EPS0, MU0
from pi_oracles.lines import parallel_plate_line, skin_depth
from pi_oracles.resistance import two_contact_spreading_resistance

A, B = 0.100, 0.080
XY = ((0.022, 0.017), (0.071, 0.058))
PAIR = PlanePair()
LOSSLESS = PlanePair(tan_d=0.0, sigma=math.inf)


def db(z):
    return 20 * np.log10(np.abs(z))


def circ_ports(r=0.25e-3):
    return [CircularPort(x, y, r) for x, y in XY]


def square_ports(w=1e-3):
    return [SquarePort(x, y, w) for x, y in XY]


@pytest.mark.parametrize("model", ["loss_tangent", "surface_impedance"])
def test_uniform_mode_is_the_plane_capacitance(model):
    f = np.array([1e6, 1e8])
    z = rect_plane_pair_z_circular(A, B, circ_ports(), PAIR, f, nmax=1, model=model)
    cap = EPS0 * PAIR.eps_r * A * B / PAIR.d
    loss = PAIR.tan_d + (skin_depth(f, PAIR.sigma) / PAIR.d if model == "loss_tangent" else 0.0)
    expect = 1 / (1j * 2 * np.pi * f * cap * (1 - 1j * loss))
    np.testing.assert_allclose(z[:, 0, 0], expect, rtol=1e-12)
    np.testing.assert_allclose(z[:, 0, 1], expect, rtol=1e-12)


def test_reciprocity_and_port_order():
    f = np.array([3e7, 7.3e8])
    ports = [SquarePort(0.022, 0.017, 1e-3), SquarePort(0.071, 0.058, 0.4e-3)]
    z = rect_plane_pair_z_square(A, B, ports, PAIR, f, nmax=400)
    zr = rect_plane_pair_z_square(A, B, ports[::-1], PAIR, f, nmax=400)
    np.testing.assert_allclose(z[:, 0, 1], z[:, 1, 0], rtol=0)
    np.testing.assert_allclose(zr[:, 0, 0], z[:, 1, 1], rtol=1e-13)
    np.testing.assert_allclose(zr[:, 0, 1], z[:, 0, 1], rtol=1e-13)


def test_truncation_3000_vs_4500_with_circular_ports():
    """3,000 vs 4,500 terms, circular ports, every 20th of 120 frequencies."""
    f = np.geomspace(1e6, 2e9, 120)[::20]
    z1 = rect_plane_pair_z_circular(A, B, circ_ports(), PAIR, f, 3000)
    z2 = rect_plane_pair_z_circular(A, B, circ_ports(), PAIR, f, 4500)
    assert np.abs(db(z1[:, 0, 0]) - db(z2[:, 0, 0])).max() < 0.005
    assert np.abs(db(z1[:, 1, 0]) - db(z2[:, 1, 0])).max() < 1e-6


def test_truncation_square_ports():
    f = np.geomspace(1e6, 2e9, 120)[::20]
    z1 = rect_plane_pair_z_square(A, B, square_ports(), PAIR, f, 3000)
    z2 = rect_plane_pair_z_square(A, B, square_ports(), PAIR, f, 4500)
    assert np.abs(db(z1) - db(z2)).max() < 0.005


F_HARD = np.array([1e6, 4.6e7, 2.6857e8, 5.94e8, 2e9])  # includes the |Z11| minimum near 270 MHz


def test_accelerated_sum_converges():
    z1 = rect_plane_pair_z_circular_accelerated(A, B, circ_ports(), PAIR, F_HARD, 1000)
    z2 = rect_plane_pair_z_circular_accelerated(A, B, circ_ports(), PAIR, F_HARD, 2000)
    assert np.abs(db(z1) - db(z2)).max() < 1e-5


@pytest.mark.parametrize("model", ["loss_tangent", "surface_impedance"])
def test_plain_sum_tends_to_accelerated_sum(model):
    """The plain sum's tail falls off like 1/N; Richardson on 3000/4500 lands on the accelerated value."""
    za = rect_plane_pair_z_circular_accelerated(A, B, circ_ports(), PAIR, F_HARD, 2000, model)
    z1 = rect_plane_pair_z_circular(A, B, circ_ports(), PAIR, F_HARD, 3000, model)
    z2 = rect_plane_pair_z_circular(A, B, circ_ports(), PAIR, F_HARD, 4500, model)
    rich = 3 * z2 - 2 * z1  # Z_inf = (4500 Z2 - 3000 Z1) / 1500
    err_plain = np.abs(db(z1) - db(za)).max()
    err_rich = np.abs(db(rich) - db(za)).max()
    assert err_plain > 0.1  # the plain sum's own error at 3,000 terms
    assert err_rich < 0.01 * err_plain


def test_square_and_circle_of_equal_gmd_agree():
    """A square of side w and a circle of radius GMD(w) have the same log self term."""
    w = 1e-3
    gmd = w * math.exp(math.log(2) / 3 + math.pi / 3 - 25 / 12)  # 0.44705 w (Maxwell)
    f = np.array([1e7, 1e8])
    zs = rect_plane_pair_z_square(A, B, square_ports(w), PAIR, f, 3000)
    zc = rect_plane_pair_z_circular_accelerated(A, B, circ_ports(gmd), PAIR, f, 1000)
    assert np.abs(db(zs) - db(zc)).max() < 0.01


def test_static_limit_equals_image_method_spreading():
    """Loop term Z11 + Z22 - 2 Z21 -> j w mu0 d * (R_spread / R_s), two independent expansions."""
    f = np.array([1e3])
    z = rect_plane_pair_z_circular(A, B, circ_ports(), LOSSLESS, f, 3000)[0]
    l_loop = ((z[0, 0] + z[1, 1] - 2 * z[0, 1]) / (1j * 2 * np.pi * f[0])).real
    r_ratio = two_contact_spreading_resistance(1.0, 1.0, A, B, XY[0], XY[1], 0.25e-3)
    assert l_loop / (MU0 * LOSSLESS.d) == pytest.approx(r_ratio, rel=2e-3)


def test_surface_impedance_wavenumber_matches_parallel_plate_line():
    f = np.geomspace(1e5, 1e10, 7)
    gamma, _ = parallel_plate_line(f, PAIR.d, 1.0, PAIR.eps_r, PAIR.tan_d, PAIR.sigma)
    np.testing.assert_allclose(PAIR.k2(f, "surface_impedance"), -(gamma**2), rtol=1e-12)


def test_loss_tangent_wavenumber_is_first_order_of_surface_impedance():
    f = np.array([1e10])  # delta_s / d = 0.0066
    pair = PlanePair(tan_d=0.0)
    k_s, k_si = pair.k2(f, "loss_tangent"), pair.k2(f, "surface_impedance")
    ds = skin_depth(f, pair.sigma) / pair.d
    np.testing.assert_allclose(k_si - k_s, (2 * np.pi * f) ** 2 * MU0 * EPS0 * pair.eps_r * ds, rtol=1e-10)


def test_rect_resonances_match_the_eigenmode_table():
    """The first modes of a small plane pair (20 x 16 mm, eps_r 4.3)."""
    modes = rect_cavity_resonances(0.020, 0.016, 4.3, 6)
    expect = [(3.61432, 1, 0), (4.51790, 0, 1), (5.78573, 1, 1), (7.22864, 2, 0), (8.52435, 2, 1), (9.03580, 0, 2)]
    for (fr, m, n), (fe, me, ne) in zip(modes, expect):
        assert (m, n) == (me, ne)
        assert fr / 1e9 == pytest.approx(fe, abs=6e-6)


def test_rect_resonance_is_where_k_equals_k_mn():
    for fr, m, n in rect_cavity_resonances(A, B, 4.3, 10):
        k2 = (2 * np.pi * fr) ** 2 * MU0 * EPS0 * 4.3
        assert k2 == pytest.approx((m * np.pi / A) ** 2 + (n * np.pi / B) ** 2, rel=2e-9)


def test_circular_resonances_use_zeros_of_jn_prime():
    modes = circular_cavity_resonances(0.040, 4.3, 6)
    assert [(n, m) for _, n, m in modes[:3]] == [(1, 1), (2, 1), (0, 1)]
    scale = C0 / (2 * np.pi * 0.040 * math.sqrt(4.3))
    assert modes[0][0] / scale == pytest.approx(1.8411837813406593, rel=1e-12)
    assert modes[2][0] / scale == pytest.approx(3.8317059702075125, rel=1e-12)
    assert all(a[0] <= b[0] for a, b in zip(modes, modes[1:]))


@pytest.mark.parametrize("n", [1, 2, 5])
def test_dtn_static_form_joins_bessel_form(n):
    a, r = 0.3e-3, 1e-3
    k = 9.9e-3 / r
    lam_bessel = annulus_dtn_eigenvalue(n, k * (1 + 2e-3), a, r)  # just above the switch
    lam_static = annulus_dtn_eigenvalue(n, k, a, r)
    assert lam_bessel.real == pytest.approx(lam_static, rel=1e-4)


def test_dtn_order_zero_small_k_limit():
    a, r, k = 0.25e-3, 3e-3, 0.5 + 0.01j
    lam0 = annulus_dtn_eigenvalue(0, k, a, r)
    assert lam0 == pytest.approx(-(k**2) * (r * r - a * a) / (2 * r), rel=1e-5)


def test_dtn_matches_ode_solution():
    """lam_n from the Bessel form equals u'(R)/u(R) of a numerically integrated radial ODE."""
    from scipy.integrate import solve_ivp

    n, k, a, r = 2, 800.0 - 5j, 0.25e-3, 3e-3

    def rhs(x, y):
        u, du = y[0] + 1j * y[1], y[2] + 1j * y[3]
        d2 = -du / x + (n * n / (x * x) - k * k) * u
        return [du.real, du.imag, d2.real, d2.imag]

    sol = solve_ivp(rhs, (a, r), [1.0, 0.0, 0.0, 0.0], rtol=1e-12, atol=1e-14)
    u = sol.y[0, -1] + 1j * sol.y[1, -1]
    du = sol.y[2, -1] + 1j * sol.y[3, -1]
    assert annulus_dtn_eigenvalue(n, k, a, r) == pytest.approx(du / u, rel=1e-8)


def test_port_terms_static_limit_and_reciprocity():
    a, r = 0.25e-3, 3e-3
    gamma, zeta, beta = annulus_port_terms(1e-2, a, r)
    assert gamma == pytest.approx(1.0, abs=1e-8)
    assert zeta == pytest.approx(a * math.log(r / a), rel=1e-6)
    for k in (10.0, 400.0 - 3j):
        g, _, bt = annulus_port_terms(k, a, r)
        assert bt == pytest.approx(-g * a / r, rel=1e-12)
