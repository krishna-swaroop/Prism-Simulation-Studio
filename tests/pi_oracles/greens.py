"""Static Neumann Green's function of a rectangle in closed form (method of images).

``G(z, z')`` solves ``-lap G = delta(z - z') - 1/(a b)`` in ``0 < x < a``,
``0 < y < b`` with ``dG/dn = 0`` on the edges and zero mean over the
rectangle. It equals the modal series
``(1/(a b)) sum_{(m,n) != (0,0)} c_m c_n cos cos cos cos / k_mn^2``.

Closed form. The images of ``z'`` in the insulated walls are
``w in {z', -conj(z'), conj(z'), -z'}`` repeated with periods ``2a`` and
``2 j b``. With the Jacobi theta function ``theta_1`` of nome
``q = exp(-pi b / a)``, the doubly periodic function

    P(z) = ln|theta_1(pi z / (2a), q)| / (2 pi) - (Im z)^2 / (8 a b)

has ``lap P = sum_lattice delta - 1 / (4 a b)``. Then

    G(z, z') = -sum_w P(z - w) + 4 <P>,    <P> = ln prod_n (1 - q^{2n}) / (2 pi) - b / (24 a)

where ``<P>`` is the mean of ``P`` over one period cell (the mean of
``ln|theta_1|`` over a cell reduces to ``ln prod (1 - q^{2n})`` because the
``|Im u|`` of ``ln|sin u|`` cancels ``ln q^{1/4}``).

Source: method of images and theta-function lattice sums (Whittaker and
Watson, *A Course of Modern Analysis*, ch. 21; Morse and Feshbach, ch. 7).
Status: derived here; verified in the tests against the modal series and by
the zero-mean property. Not quoted from a single printed source.
"""

from __future__ import annotations

import math

import numpy as np

NTERMS = 40


def _swap(a, b, pts):
    """Swap axes when ``a > b`` so that the nome ``q = exp(-pi b / a) <= exp(-pi)``."""
    if a > b:
        return b, a, [(y, x) for x, y in pts]
    return a, b, list(pts)


def log_abs_theta1(u, q, nterms=NTERMS):
    """``ln |theta_1(u, q)|`` for complex ``u``, ``theta_1 = 2 sum (-1)^n q^{(n+1/2)^2} sin((2n+1) u)``.

    ``Im u`` is first reduced into ``[-s/2, s/2]``, ``s = -ln q``, by the
    quasi-periodicity ``theta_1(u + j s) = -q^{-1} e^{-2 j u} theta_1(u)``
    (and oddness), so the series never overflows and converges like
    ``exp(-s (n^2 - 1/4))``.
    """
    u = complex(u)
    if u.imag < 0:
        u = -u
    s = -math.log(q)
    k = math.floor(u.imag / s + 0.5)
    u0 = complex(math.fmod(u.real, math.pi), u.imag - k * s)
    shift = s * k * k + 2 * k * u0.imag
    # terms are bounded by exp(-s (n^2 - 1/4)); stop well below double precision
    n = np.arange(min(nterms, int(math.sqrt(60 / s + 0.25)) + 2))
    coef = (-1.0) ** n * q ** ((n + 0.5) ** 2)
    total = 2 * np.sum(coef * np.sin(u0 * (2 * n + 1)))
    return math.log(abs(total)) + shift


def log_theta1_prime0(q, nterms=NTERMS):
    """``ln |theta_1'(0, q)|``."""
    n = np.arange(nterms)
    return math.log(abs(2 * float(np.sum((-1.0) ** n * (2 * n + 1) * q ** ((n + 0.5) ** 2)))))


def _images(z):
    return (z, -z.conjugate(), z.conjugate(), -z)


def rect_neumann_green_rings(a, b, c_obs, r_obs, c_src, r_src):
    """``G`` averaged over two circles (radii ``r_obs``, ``r_src`` about ``c_obs``, ``c_src``).

    Harmonic parts average to their value at the centres (mean-value
    property); the singular term of a circle with itself averages to
    ``ln r / (2 pi)`` (requires ``r_obs == r_src`` when the centres coincide);
    the quadratic background term picks up ``(r_obs^2 + r_src^2) / 2``.
    Circles must lie inside the rectangle and must not overlap unless they are
    the same circle. ``r = 0`` gives the point value (centres distinct).
    """
    a, b, pts = _swap(a, b, [c_obs, c_src])
    (xo, yo), (xs, ys) = pts
    q = math.exp(-math.pi * b / a)
    zo, zs = complex(xo, yo), complex(xs, ys)
    same = zo == zs
    if same and r_obs != r_src:
        raise ValueError("concentric circles of different radius are not supported")
    ring = (r_obs * r_obs + r_src * r_src) / 2
    total = 0.0
    for w in _images(zs):
        dz = zo - w
        if same and w == zs:
            log_t = math.log(r_obs) + math.log(math.pi / (2 * a)) + log_theta1_prime0(q)
        else:
            log_t = float(log_abs_theta1(math.pi * dz / (2 * a), q))
        total += log_t / (2 * math.pi) - (dz.imag**2 + ring) / (8 * a * b)
    nq = np.arange(1, NTERMS)
    mean_p = float(np.sum(np.log1p(-(q ** (2 * nq))))) / (2 * math.pi) - b / (24 * a)
    return -total + 4 * mean_p
