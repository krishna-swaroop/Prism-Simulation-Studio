"""Steady and transient conduction oracles (SI units, temperatures in K or degC)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import i0, i1, k0, k1


def slab_temperature(x, length, k, q_vol=0.0, left=None, right=None):
    """Temperature in a 1-D slab ``0 <= x <= L`` with uniform generation ``q_vol`` (W/m^3).

    Each face is either a fixed temperature or a convective boundary:
    ``left`` / ``right`` are ``("T", T_s)`` or ``("h", h, T_amb)``. Solution::

        T(x) = -q x^2 / (2k) + C1 x + C0

    with ``C0``, ``C1`` from the two boundary conditions
    (``T(0) = T_s`` or ``k T'(0) = h (T(0) - T_amb)``; at ``x = L``,
    ``T(L) = T_s`` or ``-k T'(L) = h (T(L) - T_amb)``).

    Assumptions: constant ``k``, steady state, one-dimensional.
    Source: Incropera and DeWitt, *Fundamentals of Heat and Mass Transfer*,
    plane wall with and without generation. Status: verified
    (standard; limits ``h -> inf`` and ``q = 0`` tested).
    """
    q = q_vol
    rows, rhs = [], []
    for side, bc in (("left", left), ("right", right)):
        xb = 0.0 if side == "left" else length
        tq = -q * xb * xb / (2 * k)  # particular part at the face
        dq = -q * xb / k  # its derivative
        if bc[0] == "T":
            rows.append([1.0, xb])
            rhs.append(bc[1] - tq)
        else:
            h, t_amb = bc[1], bc[2]
            sgn = 1.0 if side == "left" else -1.0  # k T' = sgn h (T - T_amb)
            rows.append([-sgn * h, k - sgn * h * xb])
            rhs.append(sgn * h * (tq - t_amb) - k * dq)
    c0, c1 = np.linalg.solve(np.array(rows), np.array(rhs))
    x = np.asarray(x, dtype=float)
    return -q * x * x / (2 * k) + c1 * x + c0


def uniform_plate_temperature(power_density, h_top, h_bottom, t_amb):
    """Temperature of a uniform plate with uniform source and convection on both faces.

    ``T = T_amb + q'' / (h_top + h_bottom)`` with ``q''`` in W/m^2 of plate
    area. Assumptions: plate thin enough to be isothermal through its
    thickness, laterally infinite or insulated at its edges, constant ``h``.
    Source: energy balance; Incropera. Status: verified.
    """
    return t_amb + power_density / (h_top + h_bottom)


def disk_source_on_plate(r, power, radius, k, thickness, h_total):
    """Temperature rise of an infinite thin plate heated by a uniform disk source.

    Plate conductivity ``k``, thickness ``t``, total convection ``H`` (W/m^2K,
    both faces summed); source ``P`` spread uniformly over a disk of radius
    ``r0``, ``q'' = P / (pi r0^2)``, ``m = sqrt(H / (k t))``::

        k t lap(theta) - H theta = -q''(r)
        r <  r0:  theta = q''/H [1 - m r0 K1(m r0) I0(m r)]
        r >= r0:  theta = q''/H  m r0 I1(m r0) K0(m r)

    Point-source limit (``r0 -> 0``): ``theta = P / (2 pi k t) K0(m r)``.
    The two pieces match in value and slope at ``r0`` by the Wronskian
    ``I0 K1 + I1 K0 = 1 / x``, and ``int H theta dA = P``.

    Assumptions: plate thin (temperature uniform through thickness), infinite,
    constant ``k`` and ``H``, no radiation. Source: modified Bessel solution of
    the fin equation (Incropera, extended surfaces and circular fins;
    Carslaw and Jaeger, *Conduction of Heat in Solids*). Status: verified by
    derivation and by the energy-balance, continuity and point-source tests.
    """
    r = np.asarray(r, dtype=float)
    m = math.sqrt(h_total / (k * thickness))
    qpp = power / (math.pi * radius * radius)
    mr0 = m * radius
    inner = qpp / h_total * (1 - mr0 * k1(mr0) * i0(m * np.minimum(r, radius)))
    outer = qpp / h_total * mr0 * i1(mr0) * k0(m * np.maximum(r, radius))
    return np.where(r < radius, inner, outer)


def lumped_rc_temperature(t, t0, t_amb, resistance, capacitance, power=0.0):
    """Lumped (single-node) heating or cooling curve.

    ``T(t) = T_inf + (T0 - T_inf) exp(-t / (R C))``, ``T_inf = T_amb + P R``,
    with ``R`` the thermal resistance to ambient (K/W, ``1 / (h A)`` for
    convection) and ``C`` the heat capacity (J/K).
    Assumptions: Biot number small (isothermal body), constant ``R``, ``C``.
    Source: Incropera, *Fundamentals of Heat and Mass Transfer*, lumped capacitance method. Status: verified.
    """
    t_inf = t_amb + power * resistance
    return t_inf + (t0 - t_inf) * np.exp(-np.asarray(t, dtype=float) / (resistance * capacitance))


def parallel_conductivity(fraction, k_a, k_b):
    """Conductivity of side-by-side columns of two materials: ``f k_a + (1 - f) k_b``.

    Heat flowing along the columns sees the two in parallel, so the mean is
    weighted by area fraction ``f`` of material ``a``. This is the Wiener upper
    bound. Assumptions: the columns run the full length of the flow path.
    Source: parallel thermal resistances (Incropera, composite walls).
    Status: verified (elementary).
    """
    return fraction * k_a + (1.0 - fraction) * k_b


def layered_column_resistance(thicknesses, conductivities, area):
    """Thermal resistance through a stack of layers in series: ``sum(t_i / k_i) / A``.

    Heat flows normal to the layers through a column of cross-section ``A``
    (m^2); each layer has thickness ``t_i`` (m) and through-plane conductivity
    ``k_i`` (W/mK). Returns K/W. Assumptions: one-dimensional flow, no contact
    resistance between layers. Source: composite plane wall (Incropera).
    Status: verified (elementary; equals the slab oracle's conduction term).
    """
    t = np.asarray(thicknesses, dtype=float)
    k = np.asarray(conductivities, dtype=float)
    return float(np.sum(t / k) / area)


def parallel_trace_conductivity(coverage, k_copper, k_dielectric):
    """In-plane conductivity of a layer of parallel traces under the face-coverage rule.

    A face crossed by copper over a fraction ``e`` of its length conducts
    ``e k_cu + (1 - e) k_diel``. Across a row of
    cells holding traces that run parallel to the x axis and do not touch the
    cells' y faces, the x faces have ``e`` equal to the trace coverage ``c`` of
    the cell height and the y faces have ``e = 0``. Returns
    ``(k_along, k_across) = (c k_cu + (1 - c) k_diel, k_diel)``.

    This is the rule's own closed form, not the
    physical effective conductivity across the traces, which lies between
    ``k_diel`` and the series mix. Status: verified (definition).
    """
    return parallel_conductivity(coverage, k_copper, k_dielectric), float(k_dielectric)
