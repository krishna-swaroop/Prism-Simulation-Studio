"""L1: surface impedance, parallel-plate line, DC resistance and the static Green's function."""

import math

import numpy as np
import pytest

from pi_oracles.constants import C0, EPS0, MU0
from pi_oracles.greens import rect_neumann_green_rings
from pi_oracles.lines import parallel_plate_line, skin_depth, surface_impedance_two_sided
from pi_oracles.resistance import (
    radial_spreading_resistance,
    strip_resistance,
    two_contact_spreading_resistance,
)

SIGMA = 5.8e7
RHO = 1 / SIGMA


def test_skin_depth_of_copper_at_1_mhz():
    assert skin_depth(1e6, SIGMA) == pytest.approx(66.09e-6, rel=1e-4)
    assert skin_depth(4e6, SIGMA) == pytest.approx(skin_depth(1e6, SIGMA) / 2, rel=1e-15)


def test_surface_impedance_dc_and_thick_limits():
    t = 35e-6
    z_self, z_tr = surface_impedance_two_sided(np.array([1.0]), SIGMA, t)
    assert z_self[0] == pytest.approx(RHO / t, rel=1e-6)
    assert z_tr[0] == pytest.approx(RHO / t, rel=1e-6)
    f = np.array([1e12])
    z_self, z_tr = surface_impedance_two_sided(f, SIGMA, t)
    assert z_self[0] == pytest.approx((1 + 1j) * RHO / skin_depth(f[0], SIGMA), rel=1e-12)
    assert z_tr[0] == 0


@pytest.mark.parametrize("edge", [1e-3, 30.0])
def test_surface_impedance_branches_join(edge):
    t = 35e-6
    # f such that |g t| or Re(g t) sits on the branch edge, evaluated either side
    if edge < 1:
        f0 = 2 / (MU0 * SIGMA * (t * math.sqrt(2) / edge) ** 2) / (2 * math.pi)
    else:
        f0 = 2 / (MU0 * SIGMA * (t / edge) ** 2) / (2 * math.pi)
    f = np.array([f0 * (1 - 1e-9), f0 * (1 + 1e-9)])
    z_self, z_tr = surface_impedance_two_sided(f, SIGMA, t)
    assert z_self[0] == pytest.approx(z_self[1], rel=1e-6)
    assert abs(z_tr[0] - z_tr[1]) <= 1e-6 * abs(z_self[0])


def test_parallel_plate_line_lossless_limit():
    f = np.array([1e9])
    h, w, er = 100e-6, 5e-3, 4.3
    gamma, z0 = parallel_plate_line(f, h, w, er, 0.0, math.inf)
    om = 2 * np.pi * f[0]
    assert gamma[0] == pytest.approx(1j * om * math.sqrt(MU0 * EPS0 * er), rel=1e-12)
    assert z0[0] == pytest.approx(math.sqrt(MU0 / (EPS0 * er)) * h / w, rel=1e-12)
    assert om / gamma[0].imag == pytest.approx(C0 / math.sqrt(er), rel=1e-9)


def test_parallel_plate_line_lossy_attenuation_first_order():
    """alpha = (R'/(2 Z0) + G' Z0 / 2) for small loss, R' = 2 Re(Z_s)/w, G' = w C' tan d."""
    f = np.array([1e9])
    h, w, er, td = 100e-6, 5e-3, 4.3, 0.02
    gamma, _ = parallel_plate_line(f, h, w, er, td, SIGMA)
    z0 = math.sqrt(MU0 / (EPS0 * er)) * h / w
    rs = RHO / skin_depth(f[0], SIGMA)
    om = 2 * np.pi * f[0]
    alpha = (2 * rs / w) / (2 * z0) + om * EPS0 * er * w / h * td * z0 / 2
    assert gamma[0].real == pytest.approx(alpha, rel=0.05)


def test_strip_and_radial_resistance():
    assert strip_resistance(RHO, 0.01, 1e-3, 35e-6) == pytest.approx(RHO * 0.01 / 35e-9, rel=1e-15)
    r = radial_spreading_resistance(RHO, 35e-6, 0.3e-3, 3e-3)
    assert r == pytest.approx(RHO / (2 * math.pi * 35e-6) * math.log(10), rel=1e-15)
    with pytest.raises(ValueError):
        radial_spreading_resistance(RHO, 35e-6, 3e-3, 0.3e-3)


def test_two_contact_infinite_sheet_limit():
    r = two_contact_spreading_resistance(1.0, 1.0, 10.0, 10.0, (5.0, 5.0), (5.01, 5.0), 1e-3)
    assert r == pytest.approx(math.log(10) / math.pi, rel=1e-5)


def test_two_contact_symmetries():
    args = (RHO, 35e-6, 0.1, 0.08)
    r = two_contact_spreading_resistance(*args, (0.022, 0.017), (0.071, 0.058), 0.25e-3)
    swapped = two_contact_spreading_resistance(*args, (0.071, 0.058), (0.022, 0.017), 0.25e-3)
    transposed = two_contact_spreading_resistance(RHO, 35e-6, 0.08, 0.1, (0.017, 0.022), (0.058, 0.071), 0.25e-3)
    mirrored = two_contact_spreading_resistance(*args, (0.1 - 0.022, 0.017), (0.1 - 0.071, 0.058), 0.25e-3)
    for other in (swapped, transposed, mirrored):
        assert other == pytest.approx(r, rel=1e-12)


@pytest.mark.parametrize("aspect", [1.0, 8.0, 100.0])
def test_two_contact_does_not_depend_on_orientation(aspect):
    a, b = 0.01 * aspect, 0.01
    r = two_contact_spreading_resistance(1.0, 1.0, a, b, (0.3 * a, 0.4 * b), (0.8 * a, 0.7 * b), 1e-4)
    rt = two_contact_spreading_resistance(1.0, 1.0, b, a, (0.4 * b, 0.3 * a), (0.7 * b, 0.8 * a), 1e-4)
    assert r == pytest.approx(rt, rel=1e-12)


def test_two_contact_long_strip_limit():
    """Contacts on the axis of a long strip: R -> R_s * spacing / W plus two end spreading terms."""
    w = 0.01
    r_near = two_contact_spreading_resistance(1.0, 1.0, 1.0, w, (0.3, w / 2), (0.5, w / 2), 1e-4)
    r_far = two_contact_spreading_resistance(1.0, 1.0, 1.0, w, (0.3, w / 2), (0.7, w / 2), 1e-4)
    assert r_far - r_near == pytest.approx(0.2 / w, rel=1e-9)


def _modal_static(a, b, zo, zs, nmax=3000):
    m = np.arange(nmax)
    c = np.where(m == 0, 1.0, 2.0)
    kx, ky = m * np.pi / a, m * np.pi / b
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    k2[0, 0] = 1.0
    t = np.outer(c * np.cos(kx * zo[0]) * np.cos(kx * zs[0]), c * np.cos(ky * zo[1]) * np.cos(ky * zs[1])) / k2
    t[0, 0] = 0.0
    return t.sum() / (a * b)


@pytest.mark.parametrize("zo,zs", [((0.022, 0.017), (0.071, 0.058)), ((0.03, 0.05), (0.031, 0.01))])
def test_green_function_equals_modal_series(zo, zs):
    g = rect_neumann_green_rings(0.1, 0.08, zo, 0.0, zs, 0.0)
    assert g == pytest.approx(_modal_static(0.1, 0.08, zo, zs), abs=1e-7)
    assert g == pytest.approx(rect_neumann_green_rings(0.08, 0.1, zo[::-1], 0.0, zs[::-1], 0.0), rel=1e-12)
