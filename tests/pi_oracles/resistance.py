"""DC resistance oracles for conductor sheets and strips."""

from __future__ import annotations

import math

from .greens import rect_neumann_green_rings


def strip_resistance(rho, length, width, thickness):
    """Resistance of a uniform strip, ``R = rho L / (w t)`` (ohm).

    Assumptions: uniform current density over the cross-section (DC, no
    current crowding at the terminals: equipotential end faces). For a curved
    strip, ``L`` is the centreline arc length, which is exact only when
    ``w`` is much smaller than the radius of curvature.
    Source: Ohm's law. Status: verified.
    """
    return rho * length / (width * thickness)


def radial_spreading_resistance(rho, thickness, r1, r2):
    """Resistance between concentric circles on a sheet, ``rho / (2 pi t) ln(r2 / r1)``.

    Assumptions: equipotential circles at ``r1 < r2``, uniform sheet of
    thickness ``t``, purely radial current. Source: Laplace's equation in
    polar coordinates. Status: verified.
    """
    if not 0 < r1 < r2:
        raise ValueError("need 0 < r1 < r2")
    return rho / (2 * math.pi * thickness) * math.log(r2 / r1)


def two_contact_spreading_resistance(rho, thickness, a, b, c1, c2, r0):
    """Resistance between two circular contacts on an insulated rectangle (method of images).

    A sheet ``0 <= x <= a``, ``0 <= y <= b`` with insulated edges; current
    ``I`` enters uniformly on the circle of radius ``r0`` about ``c1`` and
    leaves on the circle about ``c2``; the voltage of a contact is its
    circle average (the same port definition as
    :func:`pi_oracles.cavity.rect_plane_pair_z_circular`). With
    ``R_s = rho / t`` and ``G`` the static Neumann Green's function of the
    rectangle in closed form (images summed with Jacobi theta functions,
    :mod:`pi_oracles.greens`)::

        R = R_s [G(1, 1) + G(2, 2) - 2 G(1, 2)]        (circle-averaged)

    Assumptions: uniform sheet, contacts fully inside the rectangle and not
    overlapping. Source: method of images for the Neumann problem in a
    rectangle (Morse and Feshbach, ch. 7; Whittaker and Watson, ch. 21 for
    theta functions). Status: verified by derivation and in the tests against
    the static limit of the cavity modal sum (an independent eigenfunction
    expansion) and the infinite-sheet limit ``R -> (R_s / pi) ln(D / r0)``.
    """
    for x, y in (c1, c2):
        if min(x, a - x, y, b - y) <= r0:
            raise ValueError("contact circle must lie inside the rectangle")
    if math.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= 2 * r0:
        raise ValueError("contacts overlap")
    g11 = rect_neumann_green_rings(a, b, c1, r0, c1, r0)
    g22 = rect_neumann_green_rings(a, b, c2, r0, c2, r0)
    g12 = rect_neumann_green_rings(a, b, c1, r0, c2, r0)
    return rho / thickness * (g11 + g22 - 2 * g12)
