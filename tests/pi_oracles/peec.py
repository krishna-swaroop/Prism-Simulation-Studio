"""Partial-inductance oracles for the PEEC kernels by direct quadrature.

Independent of the engine's closed forms and series: these integrate the
Neumann kernel numerically, so they check the antiderivatives, the barrel
decompositions and the far-field expansion.

Conventions: current along ``x`` for boxes, along ``z`` for barrels; lengths in
metres, results in henry, ``mu0 = 4 pi 1e-7``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special

from .constants import MU0

QUAD = {"epsabs": 0.0, "epsrel": 1e-12, "limit": 400}


def _g(s, d):
    """Grover's filament antiderivative ``s asinh(s/d) - sqrt(s^2 + d^2)``."""
    return s * np.arcsinh(s / d) - np.sqrt(s * s + d * d)


def axial_corners(span1, span2):
    """``(s, c)`` corner terms of two axial spans: ``M = mu0/(4 pi) sum c G(s, d)``."""
    (a1, b1), (a2, b2) = span1, span2
    return ((b2 - a1, 1.0), (b2 - b1, -1.0), (a2 - a1, -1.0), (a2 - b1, 1.0))


def filament_kernel(d, span1, span2):
    """``sum c G(s, d)`` for two parallel filaments ``d > 0`` apart."""
    return sum(c * _g(s, d) for s, c in axial_corners(span1, span2))


def collinear_filaments(span1, span2):
    """Two filaments on one line without overlap (finite limit, H).

    As ``d -> 0``, ``G(s, d) = |s| ln(2|s|) - |s| - |s| ln d + O(d)``; the
    ``ln d`` and constant parts carry ``sum c |s| = 2 * overlap = 0``, leaving
    ``mu0/(4 pi) sum c |s| ln |s|``. Raises for overlapping spans (infinite).
    """
    (a1, b1), (a2, b2) = span1, span2
    if min(b1, b2) > max(a1, a2):
        raise ValueError("overlapping collinear filaments: infinite")
    total = sum(c * abs(s) * math.log(abs(s)) for s, c in axial_corners(span1, span2) if s != 0.0)
    return MU0 / (4 * math.pi) * total


def _offset_distribution(lo1, hi1, lo2, hi2):
    """Distribution of ``u = p2 - p1`` along a transverse axis.

    Returns ``("delta", u0)`` or ``("density", w, lo, hi, breaks)`` with
    ``int w = 1``: uniform when one body has extent, the trapezoid
    (convolution of two uniforms) when both have.
    """
    e1, e2 = hi1 - lo1, hi2 - lo2
    if e1 == 0.0 and e2 == 0.0:
        return ("delta", lo2 - lo1)
    if e1 == 0.0:
        return ("density", lambda u: 1.0 / e2, lo2 - lo1, hi2 - lo1, [])
    if e2 == 0.0:
        return ("density", lambda u: 1.0 / e1, lo2 - hi1, lo2 - lo1, [])

    def w(u):
        return max(0.0, min(hi1, hi2 - u) - max(lo1, lo2 - u)) / (e1 * e2)

    breaks = sorted({lo2 - hi1, lo2 - lo1, hi2 - hi1, hi2 - lo1})
    return ("density", w, breaks[0], breaks[-1], breaks[1:-1])


def _integrate_axis(dist, f):
    if dist[0] == "delta":
        return f(dist[1])
    _, w, lo, hi, breaks = dist
    points = [p for p in [*breaks, 0.0] if lo < p < hi]
    value, _ = integrate.quad(lambda u: w(u) * f(u), lo, hi, points=points or None, **QUAD)
    return value


def box_pair_quadrature(box1, box2):
    """Mutual partial inductance of two parallel boxes by quadrature (H).

    Each box is ``((x0, x1), (y0, y1), (z0, z1))`` with current along ``x``
    and ``x1 > x0``; ``y`` or ``z`` extents may be zero (sheet, filament).
    Method: the ``x`` double integral in closed form (Grover's filament
    formula), then the transverse offsets ``(u, v)`` integrated against their
    distributions (``_offset_distribution``) by adaptive Gauss-Kronrod
    (``scipy.integrate.quad``, relative tolerance 1e-12, split at the
    distribution's kinks and at zero offset where the kernel has its
    logarithmic singularity).

    Assumptions: uniform current, non-magnetic medium. Status: verified
    against the Hoer-Love closed form for solid bars in the L1 tests.
    """
    span1, span2 = box1[0], box2[0]
    dy = _offset_distribution(*box1[1], *box2[1])
    dz = _offset_distribution(*box1[2], *box2[2])
    if dy[0] == "delta" and dz[0] == "delta" and math.hypot(dy[1], dz[1]) == 0.0:
        return collinear_filaments(span1, span2)
    total = _integrate_axis(dy, lambda u: _integrate_axis(dz, lambda v: filament_kernel(math.hypot(u, v), span1, span2)))
    return MU0 / (4 * math.pi) * total


def _ring_mean_g(s, r1, r2):
    """Angular mean of ``G(s, d)`` over coaxial rings of radii ``r1``, ``r2``.

    With ``A = s^2 + r1^2 + r2^2``, ``B = 2 r1 r2``: ``d^2 G / ds^2 = (s^2 + d^2)^(-1/2)``,
    whose angular mean is ``(2/pi) K(2B/(A+B)) / sqrt(A+B)``, and
    ``G(0, d) = -d``, ``dG/ds(0, d) = 0``, so
    ``<G>(s) = -<d> + int_0^s (s - t) <(t^2 + d^2)^(-1/2)> dt`` (adaptive
    quadrature; the integrand has a logarithmic endpoint singularity when
    ``r1 == r2``) with
    ``<d> = (2/pi)(r1 + r2) E(4 r1 r2 / (r1 + r2)^2)``.
    """
    s = abs(s)
    rs = r1 + r2
    mean_d = 2 / math.pi * rs * special.ellipe(4 * r1 * r2 / (rs * rs)) if rs > 0 else 0.0
    if s == 0.0:
        return -mean_d

    def inv(t):
        q = t * t + rs * rs
        # K as a function of 1 - m = ((r1 - r2)^2 + t^2) / q, exact near m = 1.
        return 2 / math.pi * special.ellipkm1(((r1 - r2) ** 2 + t * t) / q) / math.sqrt(q)

    # The integrand peaks within |r1 - r2| of t = 0; split there by decades.
    gap = abs(r1 - r2)
    points = [gap * 10.0**k for k in range(8) if 0.0 < gap * 10.0**k < s]
    value, _ = integrate.quad(lambda t: (s - t) * inv(t), 0.0, s, points=points or None, **QUAD)
    return -mean_d + value


def _radial_integral(r_in, r_out, f, points):
    """Mean of ``f(r)`` over an area-uniform annulus (a point for a shell)."""
    if r_in == r_out:
        return f(r_out)
    pts = [p for p in points if r_in < p < r_out]
    value, _ = integrate.quad(lambda r: 2 * r * f(r), r_in, r_out, points=pts or None, **QUAD)
    return value / (r_out * r_out - r_in * r_in)


def coaxial_barrel_mutual(span1, radii1, span2, radii2):
    """Mutual partial inductance of two coaxial barrels (H).

    ``span = (z0, z1)``, ``radii = (r_inner, r_outer)``; uniform axial current
    over each annulus (``r_inner == r_outer``: thin tube). Exact angular mean
    by elliptic integrals (``_ring_mean_g``), adaptive quadrature in ``t``
    and in both radii (split at ``r1 = r2`` and the other annulus's radii).
    Assumptions: uniform current, coaxial. Status: verified by derivation;
    agrees with the thin-wire limit in the L1 tests.
    """
    corners = axial_corners(span1, span2)

    def inner(r2):
        return _radial_integral(*radii1, lambda r1: sum(c * _ring_mean_g(s, r1, r2) for s, c in corners), [r2])

    total = _radial_integral(*radii2, inner, list(radii1))
    return MU0 / (4 * math.pi) * total


def _barrel_nodes(centre, radii, n_r, n_t):
    """Points and weights of an annulus: Gauss-Legendre in ``r`` (area measure), trapezoid in angle."""
    r_in, r_out = radii
    if r_in == r_out:
        rs, wr = np.array([r_out]), np.array([1.0])
    else:
        x, w = np.polynomial.legendre.leggauss(n_r)
        rs = 0.5 * (r_out - r_in) * x + 0.5 * (r_out + r_in)
        wr = w * rs * (r_out - r_in) / (r_out * r_out - r_in * r_in)
    th = 2 * math.pi * np.arange(n_t) / n_t
    px = centre[0] + np.outer(rs, np.cos(th)).ravel()
    py = centre[1] + np.outer(rs, np.sin(th)).ravel()
    w = np.outer(wr, np.full(n_t, 1.0 / n_t)).ravel()
    return px, py, w


def disjoint_barrel_mutual(centre1, span1, radii1, centre2, span2, radii2, n_r=24, n_t=96):
    """Mutual partial inductance of two barrels with disjoint cross-sections (H).

    Tensor rule over both cross-sections (Gauss-Legendre radially, trapezoid
    in angle, which converges geometrically for the smooth periodic integrand)
    of Grover's filament formula. Requires the gap between the outer circles to
    be positive. Status: convergence checked by refining the rule (see
    ``peec_cases``).
    """
    p1x, p1y, w1 = _barrel_nodes(centre1, radii1, n_r, n_t)
    p2x, p2y, w2 = _barrel_nodes(centre2, radii2, n_r, n_t)
    total = 0.0
    for i in range(0, len(w1), 256):
        d = np.hypot(p1x[i : i + 256, None] - p2x[None, :], p1y[i : i + 256, None] - p2y[None, :])
        total += w1[i : i + 256] @ filament_kernel(d, span1, span2) @ w2
    return MU0 / (4 * math.pi) * total
