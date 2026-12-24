"""Partial and loop inductance oracles (quasi-static, uniform current)."""

from __future__ import annotations

import itertools
import math

from .constants import MU0


def _hoer_love_f(x, y, z):
    """Sixfold antiderivative of ``1 / sqrt(x^2 + y^2 + z^2)`` (Hoer and Love 1965).

    ``d^2/dx^2 d^2/dy^2 d^2/dz^2 f = 1 / rho``. Terms whose polynomial
    prefactor vanishes are taken as their limit, zero.
    """
    x, y, z = abs(x), abs(y), abs(z)
    rho = math.sqrt(x * x + y * y + z * z)
    if rho == 0.0:
        return 0.0
    x2, y2, z2 = x * x, y * y, z * z
    total = (x2 * x2 + y2 * y2 + z2 * z2 - 3 * (x2 * y2 + y2 * z2 + z2 * x2)) * rho / 60
    for u, v, w in ((x, y, z), (y, z, x), (z, x, y)):
        u2, v2, w2 = u * u, v * v, w * w
        coef = v2 * w2 / 4 - v2 * v2 / 24 - w2 * w2 / 24
        vw = math.sqrt(v2 + w2)
        if coef != 0.0 and u != 0.0 and vw != 0.0:
            total += coef * u * math.asinh(u / vw)
        if u != 0.0 and v != 0.0 and w != 0.0:
            total -= u * v * w * w * w / 6 * math.atan(u * v / (w * rho))
    return total


def _corner_sum(f, spans):
    """``sum (-1)^... f(differences)`` for the box-pair integral of a separable kernel.

    ``spans`` holds, per axis, ``((a1, b1), (a2, b2))``: the extents of the
    two bodies. Uses ``int_a1^b1 int_a2^b2 g(x' - x) = G(b2-a1) - G(b2-b1) - G(a2-a1) + G(a2-b1)``.
    """
    per_axis = []
    for (a1, b1), (a2, b2) in spans:
        per_axis.append(((b2 - a1, 1), (b2 - b1, -1), (a2 - a1, -1), (a2 - b1, 1)))
    total = 0.0
    for combo in itertools.product(*per_axis):
        sign = 1
        for _, s in combo:
            sign *= s
        total += sign * f(*(d for d, _ in combo))
    return total


def bar_mutual_inductance(bar1, bar2):
    """Mutual partial inductance of two parallel rectangular bars (H).

    Each bar is ``((x0, x1), (y0, y1), (z0, z1))``, current uniform and along
    ``x`` in both. Formula (Hoer and Love 1965)::

        M = mu0 / (4 pi A1 A2) * sum_{corners} (+-) f(dx, dy, dz)

    with ``A1``, ``A2`` the ``y``-``z`` cross-section areas and ``f`` the
    closed-form sixfold antiderivative of ``1 / r`` (``_hoer_love_f``); the
    64-term corner sum is the exact volume integral of
    ``mu0 / (4 pi A1 A2) * 1 / |r - r'|``.

    Assumptions: uniform current density (DC or thin conductor), straight
    parallel bars, homogeneous non-magnetic medium. The corner sum loses about
    ``log10((D / s)^4)`` digits when the separation ``D`` exceeds the size
    ``s``; use the filament formula there. Source: C. Hoer, C. Love, "Exact
    inductance equations for rectangular conductors with applications to more
    complicated geometries", J. Res. NBS 69C(2), 1965; Ruehli 1972. Status: the antiderivative is written from memory of the
    published form; it is verified here by (1) direct Gauss quadrature of the sixfold integral for
    separated bars, (2) the filament limit. Treat as verified by test, not by
    comparison with the printed paper.
    """
    spans = [((bar1[i][0], bar1[i][1]), (bar2[i][0], bar2[i][1])) for i in range(3)]
    area1 = (bar1[1][1] - bar1[1][0]) * (bar1[2][1] - bar1[2][0])
    area2 = (bar2[1][1] - bar2[1][0]) * (bar2[2][1] - bar2[2][0])
    return MU0 / (4 * math.pi * area1 * area2) * _corner_sum(_hoer_love_f, spans)


def bar_self_inductance(length, width, thickness):
    """Self partial inductance of a rectangular bar, ``L_p = M(bar, bar)`` (H).

    Current along ``length``; cross-section ``width x thickness`` (metres).
    The unit-cube check value is ``1.8823126443896598e-10`` H for a
    1 mm cube.
    Long-bar limit: ``(mu0 l / 2 pi)(ln(2 l / (w + t)) + 1/2 + 0.2235 (w + t) / l)``
    (Ruehli 1972, after Grover).

    Assumptions, source and status: as :func:`bar_mutual_inductance`.
    """
    bar = ((0.0, length), (0.0, width), (0.0, thickness))
    return bar_mutual_inductance(bar, bar)


def filament_mutual_inductance(d, span1, span2):
    """Mutual inductance of two parallel straight filaments at distance ``d`` (H).

    ``span1 = (a1, b1)``, ``span2 = (a2, b2)``: the axial extents. Formula::

        M = mu0 / (4 pi) [G(b2 - a1) - G(b2 - b1) - G(a2 - a1) + G(a2 - b1)]
        G(s) = s asinh(s / d) - sqrt(s^2 + d^2)

    Equal aligned filaments of length ``l`` reduce to Grover's
    ``mu0 l / (2 pi) [asinh(l/d) - sqrt(1 + d^2/l^2) + d/l]``.

    Assumptions: thin filaments, ``d > 0``. Source: Neumann formula
    integrated in closed form; Grover, *Inductance Calculations*, 1946
    (Campbell's general formula for parallel filaments).
    Status: verified by derivation; the aligned case is checked against the
    textbook form to 1e-12 in the tests.
    """

    def g(s):
        return s * math.asinh(s / d) - math.sqrt(s * s + d * d)

    (a1, b1), (a2, b2) = span1, span2
    return MU0 / (4 * math.pi) * (g(b2 - a1) - g(b2 - b1) - g(a2 - a1) + g(a2 - b1))


def grover_aligned_filaments(length, d):
    """Grover's closed form for two equal, aligned parallel filaments (H).

    ``M = mu0 l / (2 pi) [ln(l/d + sqrt(1 + l^2/d^2)) - sqrt(1 + d^2/l^2) + d/l]``.
    Source: Grover 1946; Paul, *Inductance: Loop and Partial*,
    2010. Status: verified (standard textbook form).
    """
    r = length / d
    return MU0 * length / (2 * math.pi) * (math.log(r + math.sqrt(1 + r * r)) - math.sqrt(1 + 1 / (r * r)) + 1 / r)


def round_wire_self_partial(length, radius, internal=True):
    """Self partial inductance of a straight round wire (H).

    External part, with the current on the wire axis seen from the surface::

        L_ext = mu0 / (2 pi) [l asinh(l / r) - sqrt(l^2 + r^2) + r]

    plus ``mu0 l / (8 pi)`` internal inductance for uniform (DC) current when
    ``internal`` is true. Assumptions: ``r << l`` for the internal term to be
    the textbook value. Source: Grover 1946; Paul 2010 (partial inductance of
    a round wire). Status: verified by derivation (it is
    :func:`filament_mutual_inductance` at distance ``r`` with itself).
    """
    ext = filament_mutual_inductance(radius, (0.0, length), (0.0, length))
    return ext + (MU0 * length / (8 * math.pi) if internal else 0.0)


def rectangular_loop_inductance(side_a, side_b, radius, internal=True):
    """Inductance of a rectangular loop of round wire (H).

    Sum of partial inductances: four sides, minus the mutuals of opposite
    sides (perpendicular sides have none)::

        L = 2 Lp(a) + 2 Lp(b) - 2 M(a; b) - 2 M(b; a)

    In the thin-wire limit this is Grover's formula
    ``(mu0/pi)[a ln(2a/r) + b ln(2b/r) - a asinh(a/b) - b asinh(b/a)
    + 2 sqrt(a^2 + b^2) - 2(a + b)] + mu0 (a + b) / (4 pi)`` (last term:
    internal inductance, uniform current).

    Assumptions: ``r << a, b``; corners not modelled (the partial sides meet at
    points). Source: Grover 1946; Ruehli 1972 loop = sum of
    partials; Paul 2010. Status: verified by derivation; the printed Grover
    form is checked against the partial sum in the tests (they differ only by
    ``O(r / side)``).
    """
    lp = round_wire_self_partial
    ma = filament_mutual_inductance(side_b, (0.0, side_a), (0.0, side_a))
    mb = filament_mutual_inductance(side_a, (0.0, side_b), (0.0, side_b))
    return 2 * lp(side_a, radius, internal) + 2 * lp(side_b, radius, internal) - 2 * ma - 2 * mb


def grover_rectangular_loop(side_a, side_b, radius, internal=True):
    """Grover's thin-wire formula for a rectangular loop of round wire (H).

    See :func:`rectangular_loop_inductance`. Source: Grover 1946; Paul 2010.
    Status: verified by derivation from partial inductances (the book was
    not available to compare the printed equation).
    """
    a, b, r = side_a, side_b, radius
    diag = math.hypot(a, b)
    val = a * math.log(2 * a / r) + b * math.log(2 * b / r)
    val += -a * math.asinh(a / b) - b * math.asinh(b / a) + 2 * diag - 2 * (a + b)
    out = MU0 / math.pi * val
    return out + (MU0 * (a + b) / (4 * math.pi) if internal else 0.0)


def busbar_inductance_per_length(width, spacing):
    """Ideal loop inductance per length of a wide parallel-plate busbar, ``mu0 d / w`` (H/m).

    Assumptions: ``w >> d``, uniform field between the plates, none outside.
    Source: Ampere's law. Status: verified.
    """
    return MU0 * spacing / width


def strip_pair_inductance_per_length(width, spacing):
    """Loop inductance per length of two thin parallel strips, uniform current (H/m).

    Geometric-mean-distance method (2D)::

        L' = (mu0 / pi) [ln GMD_12 - ln GMD_11]
        ln GMD_11 = ln w - 3/2
        ln GMD_12 = [ (w^2 - d^2)/2 ln(w^2 + d^2) - 3 w^2 / 2 + 2 w d atan(w/d) + d^2 ln d ] / w^2

    Tends to ``mu0 d / w`` as ``w / d -> inf`` (``ln GMD_12 - ln GMD_11 ->
    pi d / w``). This includes the fringing field of the strips but keeps the
    current uniform across the width, which is the DC distribution; at high
    frequency current crowds to the facing edges and the inductance is lower.

    Assumptions: zero-thickness strips, infinitely long, uniform current.
    Source: Grover 1946 (GMD of a line segment and between parallel
    segments); derivation in the docstring. Status: verified by derivation
    and numerical quadrature in the tests.
    """
    w, d = width, spacing
    ln11 = math.log(w) - 1.5
    ln12 = (0.5 * (w * w - d * d) * math.log(w * w + d * d) - 1.5 * w * w + 2 * w * d * math.atan(w / d) + d * d * math.log(d)) / (w * w)
    return MU0 / math.pi * (ln12 - ln11)
