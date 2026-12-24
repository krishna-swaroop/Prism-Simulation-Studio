"""Plane-pair cavity oracles: modal-sum port impedance, resonances, via annulus.

Single gap of height ``d`` between two plates, dielectric ``eps_r``,
``tan_d``, plate conductivity ``sigma``. The gap voltage obeys

    -lap(V) - k^2 V = j w mu0 d J          dV/dn = 0 on the plate edge

(magnetic-wall cavity model). Time convention ``exp(+j w t)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0, jnp_zeros, jv, jvp, yv, yvp

from .constants import C0, EPS0, MU0
from .greens import rect_neumann_green_rings
from .lines import skin_depth, surface_impedance_two_sided


@dataclass(frozen=True)
class PlanePair:
    """Dielectric gap and plate material of a single plane pair (SI units).

    ``t`` is the plate thickness used by the ``surface_impedance`` model
    (``None``: thick plates). The ``loss_tangent`` model ignores it.
    """

    d: float = 100e-6
    eps_r: float = 4.3
    tan_d: float = 0.02
    sigma: float = 5.8e7
    t: float | None = None

    def series_impedance(self, f, model: str = "loss_tangent"):
        """Series impedance per square of the gap, ``Z'`` (ohm), the source factor of the modal sum.

        ``loss_tangent``: ``j w mu0 d`` (conductor loss is carried only by ``k^2``).
        ``surface_impedance``: ``j w mu0 d + 2 Z_self``, the gap and the
        surface impedance of both plates.
        """
        om = 2 * np.pi * np.asarray(f, dtype=float)
        if model == "loss_tangent":
            return 1j * om * MU0 * self.d
        if model == "surface_impedance":
            z_self, _ = surface_impedance_two_sided(f, self.sigma, self.t)
            return 1j * om * MU0 * self.d + 2 * z_self
        raise ValueError(f"unknown loss model {model!r}")

    def k2(self, f, model: str = "loss_tangent"):
        """Complex squared wavenumber ``k^2`` (1/m^2) of the lossy gap.

        ``model="loss_tangent"`` (default): conductor loss as an addition to the
        dielectric's loss tangent::

            k^2 = w^2 mu0 eps0 eps_r (1 - j (tan_d + delta_s / d))

        with ``delta_s`` the skin depth: dielectric loss plus the conductor
        loss of both plates, ``2 Re(Z_s) / (w mu0 d) = delta_s / d``, to first
        order. It drops the plates' internal inductance (``+delta_s / d`` in
        the real part) and the product of the two losses. Combined with the
        source factor ``j w mu0 d`` it also makes the uniform (0, 0) mode
        lossy: ``Z_00 = 1 / (j w C (1 - j (tan_d + delta_s / d)))``, whereas
        conductor loss cannot act on a mode that carries no sheet current. At
        1 MHz with a 100 um gap ``delta_s / d`` is about 0.66, so the
        model's low-frequency resistance (about 24 ohm on the fixture plane) is a
        property of the model, not of the board.

        ``model="surface_impedance"``: ``k^2 = -Z' Y'`` with
        ``Z' = j w mu0 d + 2 Z_self`` and ``Y' = j w eps0 eps_r (1 - j tan_d) / d``,
        a single gap between two lossy plates. With thick plates::

            k^2 = w^2 mu0 eps0 eps_r (1 - j tan_d) (1 + (1 - j) delta_s / d)

        and, with the matching source factor ``Z'``, ``Z_00 = 1 / (j w C (1 - j tan_d))``.

        Source: cavity model of plane pairs (T. Okoshi, *Planar Circuits for
        Microwaves and Lightwaves*, 1985); telegrapher form of the
        parallel-plate line. Status: ``loss_tangent`` verified as the first
        order of ``surface_impedance`` in the tests; ``surface_impedance`` verified by derivation and by the parallel-plate
        line cross-check in the tests.
        """
        f = np.asarray(f, dtype=float)
        om = 2 * np.pi * f
        if model == "loss_tangent":
            loss = self.tan_d + skin_depth(f, self.sigma) / self.d
            return om**2 * MU0 * EPS0 * self.eps_r * (1 - 1j * loss)
        y = 1j * om * EPS0 * self.eps_r * (1 - 1j * self.tan_d) / self.d
        return -self.series_impedance(f, model) * y


@dataclass(frozen=True)
class SquarePort:
    """Square patch port: uniform current over the patch, patch-averaged voltage."""

    x: float
    y: float
    w: float


@dataclass(frozen=True)
class CircularPort:
    """Circular port: uniform current on the circle of radius ``r``, circle-averaged voltage."""

    x: float
    y: float
    r: float


def _port_factor(port, kx, ky_row, kappa):
    """Mode-overlap factor of one port on a block of modes (rows m, columns n)."""
    cos_xy = np.cos(kx * port.x)[:, None] * np.cos(ky_row * port.y)[None, :]
    if isinstance(port, SquarePort):
        sx = np.sinc(kx * port.w / (2 * np.pi))
        sy = np.sinc(ky_row * port.w / (2 * np.pi))
        return cos_xy * sx[:, None] * sy[None, :]
    return cos_xy * j0(kappa * port.r)


def _modal_sum(a, b, ports, pair, f, nmax, model, subtract_static=False, chunk=256):
    """``Z_ij = Z' / (a b) * sum_mn c_m c_n F_i F_j / (k_mn^2 - k^2)``."""
    f = np.asarray(f, dtype=float)
    k2 = np.asarray(pair.k2(f, model), dtype=complex)
    n = len(ports)
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    acc = np.zeros((len(f), len(pairs)), dtype=complex)
    idx = np.arange(nmax)
    cm = np.where(idx == 0, 1.0, 2.0)
    ky = idx * np.pi / b
    for m0 in range(0, nmax, chunk):
        m = idx[m0 : m0 + chunk]
        kx = m * np.pi / a
        kmn2 = kx[:, None] ** 2 + ky[None, :] ** 2
        kappa = np.sqrt(kmn2)
        wt = cm[m0 : m0 + chunk][:, None] * cm[None, :]
        fac = [_port_factor(p, kx, ky, kappa) for p in ports]
        g = [wt * fac[i] * fac[j] for i, j in pairs]
        with np.errstate(divide="ignore"):
            static = np.where(kmn2 > 0, 1.0 / kmn2, 0.0) if subtract_static else 0.0
        for q in range(len(f)):
            dinv = 1.0 / (kmn2 - k2[q]) - static
            for p, gp in enumerate(g):
                acc[q, p] += np.sum(gp * dinv)
    pre = pair.series_impedance(f, model) / (a * b)
    z = np.zeros((len(f), n, n), dtype=complex)
    for p, (i, j) in enumerate(pairs):
        z[:, i, j] = z[:, j, i] = pre * acc[:, p]
    return z


def rect_plane_pair_z_square(a, b, ports, pair: PlanePair, f, nmax=3000, model="loss_tangent"):
    """Port impedance matrix of a rectangular plane pair with square patch ports.

    Formula (double cosine modal sum; ``c_0 = 1``, ``c_m = 2`` for ``m > 0``;
    ``k_x = m pi / a``, ``k_y = n pi / b``)::

        Z_ij = Z' / (a b) * sum_{m,n < nmax} c_m c_n F_i F_j / (k_x^2 + k_y^2 - k^2)
        F_i  = cos(k_x x_i) cos(k_y y_i) sinc(k_x w_i / 2) sinc(k_y w_i / 2)

    with ``sinc(u) = sin(u) / u``, ``k^2`` from :meth:`PlanePair.k2` and the
    source factor ``Z'`` from :meth:`PlanePair.series_impedance` (``j w mu0 d``
    for the default ``loss_tangent`` model).
    ``a``, ``b`` in metres; ``ports`` a list of :class:`SquarePort` (axis
    aligned, coordinates from the corner); ``f`` in Hz. Returns
    ``Z[f, i, j]`` in ohm.

    Assumptions: single gap, ``d`` much smaller than the plane and the
    wavelength (2D cavity), magnetic-wall edges (no fringing), uniform current
    over the patch and patch-averaged voltage, truncation after ``nmax`` modes
    per direction (``sinc^2`` makes the tail small: 3,000 and 4,500 terms
    differ by 2e-5 dB on the fixture plane).
    Source: cavity model (Okoshi 1985); port-shape factor of a uniform
    rectangular source. Status: verified (low-frequency capacitance limit,
    reciprocity and truncation tests).
    """
    return _modal_sum(a, b, ports, pair, f, nmax, model)


def rect_plane_pair_z_circular(a, b, ports, pair: PlanePair, f, nmax=3000, model="loss_tangent"):
    """Port impedance matrix of a rectangular plane pair with circular ports.

    Same modal sum as :func:`rect_plane_pair_z_square` with the port factor::

        F_i = cos(k_x x_i) cos(k_y y_i) J0(k_mn r_i),   k_mn = sqrt(k_x^2 + k_y^2)

    ``J0(k_mn r)`` is the exact average of each cavity mode over a circle of
    radius ``r`` (mean of four plane waves of wavenumber ``k_mn``), so a port
    is uniform current on the circle (a via barrel) with circle-averaged
    voltage. ``ports`` is a list of :class:`CircularPort`.

    Assumptions: as for the square form; the circle lies inside the plane.
    The self-term tail falls off only like ``1 / nmax`` (``J0^2 ~ 1/k_mn``):
    with 3,000 terms the missing tail is a constant 0.22 pH on the fixture plane,
    up to 0.13 dB in ``|Z11|`` near the 270 MHz minimum. Use
    :func:`rect_plane_pair_z_circular_accelerated` for reference curves.
    Source: cavity model (Okoshi 1985). Status: verified (equal-GMD agreement with the square form,
    static limit equal to the image-method spreading resistance).
    """
    return _modal_sum(a, b, ports, pair, f, nmax, model)


def rect_plane_pair_z_circular_accelerated(a, b, ports, pair: PlanePair, f, nmax=1000, model="loss_tangent"):
    """Circular-port modal sum with the static part summed in closed form (Kummer).

    Same quantity as :func:`rect_plane_pair_z_circular`, rearranged as::

        Z_ij = Z' / (a b) [ -1/k^2 + sum'_{m,n < nmax} c_m c_n F_i F_j k^2 / (k_mn^2 (k_mn^2 - k^2))
                            + a b G_ij ]

    where ``G_ij`` is the zero-mean static Neumann Green's function averaged
    over the two port circles (:func:`pi_oracles.greens.rect_neumann_green_rings`,
    method of images). The remaining series falls off like ``k^2 / k_mn^4``
    instead of ``1 / k_mn^2``, so the truncation error is a few orders of
    magnitude smaller than the plain sum's for the same ``nmax`` (1,000 and
    2,000 terms agree to 1e-7 dB on the fixture case).

    Assumptions: as :func:`rect_plane_pair_z_circular`; circles inside the
    plane and not overlapping. The mean-value property makes the closed-form
    static part exact for circles (it would not be for squares).
    Source: Kummer's series acceleration applied to the cavity modal sum; static
    Green's function by images (``greens`` module). Status: derived here,
    verified in the tests against the plain sum as ``nmax`` grows.
    """
    f = np.asarray(f, dtype=float)
    z = _modal_sum(a, b, ports, pair, f, nmax, model, subtract_static=True)
    pre = pair.series_impedance(f, model)
    for i, pi in enumerate(ports):
        for j, pj in enumerate(ports):
            g = rect_neumann_green_rings(a, b, (pi.x, pi.y), pi.r, (pj.x, pj.y), pj.r)
            z[:, i, j] += pre * g
    return z


def rect_cavity_resonances(a, b, eps_r, count):
    """First ``count`` resonances of a lossless rectangular cavity, excluding (0, 0).

    ``f_mn = c0 / (2 sqrt(eps_r)) * sqrt((m/a)^2 + (n/b)^2)``.
    Returns a list of ``(f_hz, m, n)`` sorted by frequency; degenerate modes
    are listed separately.

    Assumptions: magnetic-wall edges, ``d`` much smaller than the wavelength
    (TM_mn0 modes only), lossless dielectric.
    Source: Pozar, *Microwave Engineering*, rectangular cavity and patch
    antenna cavity model. Status: verified (standard; matches a 3D eigenmode
    solve of a 20 x 16 mm plane pair).
    """
    mmax = count + 1  # (1,0)..(count,0) already give `count` modes
    modes = []
    for m in range(mmax):
        for n in range(mmax):
            if m == 0 and n == 0:
                continue
            fr = C0 / (2 * np.sqrt(eps_r)) * np.hypot(m / a, n / b)
            modes.append((float(fr), m, n))
    modes.sort()
    return modes[:count]


def circular_cavity_resonances(radius, eps_r, count):
    """First ``count`` resonances of a lossless circular plane pair.

    ``f_nm = c0 chi'_nm / (2 pi R sqrt(eps_r))`` with ``chi'_nm`` the ``m``-th
    positive zero of ``J_n'``. Returns ``(f_hz, n, m)`` sorted by frequency;
    modes with ``n >= 1`` are doubly degenerate (cos and sin) and listed once.

    Assumptions: magnetic-wall rim, thin gap (TM_nm0 modes), lossless.
    Source: circular microstrip patch cavity model, e.g. Balanis, *Antenna
    Theory*, circular patch. Status: verified
    (standard; zeros from ``scipy.special.jnp_zeros``).
    """
    modes = []
    for n in range(count + 1):
        for m, chi in enumerate(jnp_zeros(n, count), start=1):
            fr = C0 * chi / (2 * np.pi * radius * np.sqrt(eps_r))
            modes.append((float(fr), n, m))
    modes.sort()
    return modes[:count]


def annulus_dtn_eigenvalue(n, k, a, big_r):
    """Dirichlet-to-Neumann eigenvalue ``lam_n`` on ``r = R`` of an insulated-hole annulus.

    For ``a < r < R`` the field of angular order ``n`` is
    ``u = Y_n'(ka) J_n(kr) - J_n'(ka) Y_n(kr)`` (no current through
    ``r = a``), and ``du/dr(R) = lam_n u(R)`` with::

        lam_n = k [J_n'(kR) Y_n'(ka) - Y_n'(kR) J_n'(ka)] / [J_n(kR) Y_n'(ka) - Y_n(kR) J_n'(ka)]

    For ``n >= 1`` and ``|kR| < 1e-2`` the static form
    ``lam_n = (n/R)(1 - q)/(1 + q)``, ``q = (a/R)^(2n)`` is
    returned. ``k`` may be complex.

    Assumptions: single gap, homogeneous dielectric in the annulus.
    Source: separation of variables for the 2D Helmholtz equation.
    Status: verified (static limits for
    ``n >= 1`` and ``lam_0 -> -k^2 (R^2 - a^2) / (2R)`` in the tests).
    """
    k = complex(k)
    if n >= 1 and abs(k * big_r) < 1e-2:
        q = (a / big_r) ** (2 * n)
        return (n / big_r) * (1 - q) / (1 + q)
    num = jvp(n, k * big_r) * yvp(n, k * a) - yvp(n, k * big_r) * jvp(n, k * a)
    den = jv(n, k * big_r) * yvp(n, k * a) - yv(n, k * big_r) * jvp(n, k * a)
    return k * num / den


def annulus_port_terms(k, a, big_r):
    """Order-0 source terms ``(gamma, zeta, beta)`` of a port barrel of radius ``a``.

    The barrel carries total current ``I`` outward; with
    ``s = j w mu0 d I / (2 pi a)`` the field between ``a`` and the ring ``R``
    satisfies::

        delta = Y_0'(ka) J_0(kR) - Y_0(kR) J_0'(ka)
        V(a)       = gamma V_R + zeta s,    gamma = 2 / (pi k a delta)
        dV/dr (R)  = lam_0 V_R + beta s,    beta  = -2 / (pi k R delta)
        zeta = -[Y_0(ka) J_0(kR) - Y_0(kR) J_0(ka)] / (k delta)

    ``gamma`` and ``beta`` follow from the Bessel Wronskian
    ``J_0 Y_0' - J_0' Y_0 = 2 / (pi x)``; ``beta = -gamma a / R`` is the
    reciprocity of source and averaging vectors. Static limit (``k -> 0``):
    ``gamma -> 1``, ``zeta -> a ln(R/a)``.

    Assumptions: as :func:`annulus_dtn_eigenvalue`, uniform current around
    the barrel. Source: derivation above. Status: verified (static limit,
    reciprocity relation).
    """
    k = complex(k)
    ka, kr = k * a, k * big_r
    delta = yvp(0, ka) * jv(0, kr) - yv(0, kr) * jvp(0, ka)
    gamma = 2 / (np.pi * ka * delta)
    zeta = -(yv(0, ka) * jv(0, kr) - yv(0, kr) * jv(0, ka)) / (k * delta)
    beta = -2 / (np.pi * kr * delta)
    return gamma, zeta, beta
