"""Lumped circuit oracles: R-L-C impedances and the single-resonance worst case."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def series_rlc_impedance(f, r, l, c):
    """``Z = R + j w L + 1 / (j w C)`` (ohm); ``c = inf`` drops the capacitor.

    The usual capacitor model (ESR, ESL, C). Resonance ``1 / (2 pi sqrt(LC))``,
    where ``Z = R``. Source: textbook circuit theory. Status: verified.
    """
    w = 2 * np.pi * np.asarray(f, dtype=float)
    zc = 0.0 if math.isinf(c) else 1 / (1j * w * c)
    return r + 1j * w * l + zc


def parallel_rlc_impedance(f, r, l, c):
    """``1 / Z = 1 / R + 1 / (j w L) + j w C`` (ohm).

    Peak ``Z = R`` at ``1 / (2 pi sqrt(LC))``. Source: textbook. Status: verified.
    """
    w = 2 * np.pi * np.asarray(f, dtype=float)
    return 1 / (1 / r + 1 / (1j * w * l) + 1j * w * c)


@dataclass(frozen=True)
class DampedCosine:
    """Impulse response ``h(t) = A exp(-alpha t) cos(omega t + phi)`` for ``t > 0``.

    One complex-conjugate pole pair ``-alpha +- j omega`` with residue
    ``(A / 2) exp(+- j phi)``. A response ``r exp(-alpha t) sin(omega t)``
    is ``A = r``, ``phi = -pi / 2``.
    """

    amp: float
    alpha: float
    omega: float
    phi: float

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        return self.amp * np.exp(-self.alpha * t) * np.cos(self.omega * t + self.phi)

    def laplace(self, s):
        """``H(s) = A [(s + alpha) cos phi - omega sin phi] / ((s + alpha)^2 + omega^2)``."""
        sa = np.asarray(s) + self.alpha
        return self.amp * (sa * math.cos(self.phi) - self.omega * math.sin(self.phi)) / (sa * sa + self.omega**2)


def parallel_rlc_impulse(r, l, c):
    """Impulse response of the parallel R-L-C impedance as a :class:`DampedCosine`.

    ``Z(s) = (s / C) / (s^2 + s / (RC) + 1 / (LC))``; for the underdamped case
    (``alpha = 1 / (2RC) < w0``), ``h(t) = (1/C) e^{-alpha t} [cos(w_d t) -
    (alpha / w_d) sin(w_d t)]``, i.e. ``A = w0 / (C w_d)``,
    ``phi = atan(alpha / w_d)``. Source: textbook partial fractions.
    Status: verified (``laplace`` equals :func:`parallel_rlc_impedance`).
    """
    alpha = 1 / (2 * r * c)
    w0 = 1 / math.sqrt(l * c)
    if alpha >= w0:
        raise ValueError("parallel R-L-C is not underdamped")
    wd = math.sqrt(w0 * w0 - alpha * alpha)
    return DampedCosine(w0 / (c * wd), alpha, wd, math.atan(alpha / wd))


def _segments(h: DampedCosine):
    """Signed areas: first partial segment, first full half-cycle, decay ratio."""
    a, w, phi = h.alpha, h.omega, h.phi
    den = a * a + w * w

    def anti(t):  # antiderivative of exp(-a t) cos(w t + phi)
        return math.exp(-a * t) * (w * math.sin(w * t + phi) - a * math.cos(w * t + phi)) / den

    # first zero t1 > 0 of cos(w t + phi): w t1 + phi = pi/2 + n pi
    n = math.floor((phi - math.pi / 2) / math.pi) + 1
    t1 = (math.pi / 2 + n * math.pi - phi) / w
    if t1 <= 0:
        t1 += math.pi / w
    first = h.amp * (anti(t1) - anti(0.0))
    x = math.exp(-a * math.pi / w)
    full = h.amp * w * math.exp(-a * t1) * (1 + x) / den  # magnitude of segment k = 1
    sign1 = math.copysign(1.0, math.cos(w * t1 + phi + math.pi / 2))  # h at mid-segment
    return first, sign1 * full, x


def damped_resonance_integrals(h: DampedCosine):
    """Exact ``(int h dt, int max(h, 0) dt, int max(-h, 0) dt, int |h| dt)`` over ``t > 0``.

    Between consecutive zeros ``t_k`` of ``cos(omega t + phi)`` the integral
    is ``A omega (e^{-alpha t_k} + e^{-alpha t_{k+1}}) / (alpha^2 + omega^2)``
    in magnitude, alternating in sign, a geometric series of ratio
    ``x = exp(-alpha pi / omega)``. With ``c1`` the first full half-cycle::

        sum_{k>=1} |c_k| = |c1| / (1 - x)          (alternate terms: /(1 - x^2))

    For ``h = r e^{-alpha t} sin(omega t)`` this gives
    ``int |h| = r omega / (alpha^2 + omega^2) * coth(pi alpha / (2 omega))``,
    which is ``(r / omega) coth`` to first order in ``alpha / omega``.

    Assumptions: ``alpha > 0``, ``omega > 0``. Source: direct integration;
    geometric series of half-cycle areas.
    Status: verified by derivation and by numerical quadrature in the tests.
    """
    first, c1, x = _segments(h)
    odd = c1 / (1 - x * x)  # segments 1, 3, 5, ... share the sign of c1
    even = -c1 * x / (1 - x * x)  # segments 2, 4, ...
    pos = max(first, 0.0) + max(odd, 0.0) + max(even, 0.0)
    neg = -min(first, 0.0) - min(odd, 0.0) - min(even, 0.0)
    return pos - neg, pos, neg, pos + neg


def worst_case_excursion(h: DampedCosine, i_min, i_max):
    """Worst-case response of one damped resonance to an amplitude-bounded current.

    ``i(t)`` in ``[i_min, i_max]``, no slew limit, no direct term::

        max droop    = i_min Z(0) + (i_max - i_min) int max( h, 0)
        max rise     = i_min Z(0) - (i_max - i_min) int max(-h, 0)
        peak to peak = (i_max - i_min) int |h|

    ``Z(0) = int h``. Returns ``(droop, rise, peak_to_peak)`` in volts; "rise"
    is the most negative ``v = h * i``. Source: reverse-pulse / L1-norm bound.
    Status: the closed-form integrals are verified by quadrature in the tests.
    """
    z0, pos, neg, total = damped_resonance_integrals(h)
    swing = i_max - i_min
    return i_min * z0 + swing * pos, i_min * z0 - swing * neg, swing * total
