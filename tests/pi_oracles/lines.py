"""Conductor surface impedance and the parallel-plate transmission line.

Time convention ``exp(+j w t)`` throughout; a lossy dielectric has
``eps = eps0 eps_r (1 - j tan_d)``.
"""

from __future__ import annotations

import numpy as np

from .constants import EPS0, MU0


def skin_depth(f, sigma):
    """Skin depth ``delta = sqrt(2 / (w mu0 sigma))`` in metres.

    Assumptions: non-magnetic good conductor (``mu = mu0``), ``sigma`` in S/m.
    Source: any electromagnetics text, e.g. Ramo, Whinnery, Van Duzer,
    *Fields and Waves in Communication Electronics* (skin effect chapter).
    Status: verified (standard).
    """
    w = 2 * np.pi * np.asarray(f, dtype=float)
    return np.sqrt(2.0 / (w * MU0 * sigma))


def surface_impedance_two_sided(f, sigma, t=None):
    """Two-sided surface impedance of a conductor slab, ``(Z_self, Z_tr)`` in ohm.

    Formula, with ``rho = 1 / sigma`` and
    ``g = (1 + j) / delta``::

        Z_self = g rho coth(g t)       Z_tr = g rho / sinh(g t)

    ``t = None`` is the semi-infinite conductor: ``Z_self = (1 + j) rho / delta``,
    ``Z_tr = 0``. Small ``|g t|`` (< 1e-3) uses the series
    ``Z_self = rho/t + g^2 rho t / 3``, ``Z_tr = rho/t - g^2 rho t / 6``; large
    ``Re(g t)`` (> 30) uses the thick limit.

    Assumptions: one-dimensional field penetration (slab much wider than thick),
    uniform conductivity, no roughness, quasi-static conductor
    (``sigma >> w eps``). Source: diffusion of the field into a slab, solved
    as a short transmission line terminated by the field-free outer face
    (standard internal-impedance result, e.g. Ramo, Whinnery, Van Duzer).
    Status: verified by derivation and by its DC and
    high-frequency limits in the tests. ``sigma = inf`` returns zeros.
    """
    f = np.asarray(f, dtype=float)
    if np.isinf(sigma):  # perfect conductor
        zero = np.zeros(f.shape, dtype=complex)
        return zero, zero.copy()
    rho = 1.0 / sigma
    g = (1 + 1j) / skin_depth(f, sigma)
    if t is None:
        return g * rho, np.zeros_like(g)
    gt = g * t
    small = np.abs(gt) < 1e-3
    large = gt.real > 30
    mid = ~(small | large)
    z_self = np.empty_like(gt)
    z_tr = np.empty_like(gt)
    z_self[mid] = g[mid] * rho / np.tanh(gt[mid])
    z_tr[mid] = g[mid] * rho / np.sinh(gt[mid])
    z_self[small] = rho / t + g[small] ** 2 * rho * t / 3
    z_tr[small] = rho / t - g[small] ** 2 * rho * t / 6
    z_self[large] = g[large] * rho
    z_tr[large] = 0
    return z_self, z_tr


def parallel_plate_line(f, h, w, eps_r, tan_d, sigma, t=None):
    """Propagation constant and characteristic impedance of a parallel-plate line.

    Two identical plates of width ``w`` separated by a dielectric of height
    ``h`` (metres). Per unit length::

        Z' = (j w mu0 h + 2 Z_s) / w        Y' = j w eps0 eps_r (1 - j tan_d) w / h
        gamma = sqrt(Z' Y')                  Z0 = sqrt(Z' / Y')

    with ``Z_s`` the ``Z_self`` of :func:`surface_impedance_two_sided` (the
    outer plate faces carry no current; ``t = None`` means thick plates).
    Returns ``(gamma [1/m], Z0 [ohm])``; the principal root is taken, so
    ``Re gamma >= 0`` and ``Re Z0 > 0``.

    Assumptions: TEM-like quasi-TEM mode, ``w >> h`` (no fringing), constant
    ``eps_r`` and ``tan_d`` (no dispersion model), surface-impedance boundary
    on each plate. Source: the telegrapher's equations with the
    parallel-plate ``L``, ``C`` (Ramo, Whinnery, Van Duzer).
    Status: verified (standard), checked by the lossless and DC limits.
    """
    f = np.asarray(f, dtype=float)
    om = 2 * np.pi * f
    z_s, _ = surface_impedance_two_sided(f, sigma, t)
    zp = (1j * om * MU0 * h + 2 * z_s) / w
    yp = 1j * om * EPS0 * eps_r * (1 - 1j * tan_d) * w / h
    gamma = np.sqrt(zp * yp)
    gamma = np.where(gamma.real < 0, -gamma, gamma)
    z0 = np.sqrt(zp / yp)
    z0 = np.where(z0.real < 0, -z0, z0)
    return gamma, z0
