"""Resistance of a sharp right-angle bend in a uniform strip, by converged finite differences.

The often quoted rule "a right-angle corner counts as about 0.56 of a square"
is checked here numerically rather than taken from a citation (the analytic treatment of the bend is Hagedorn and Hall, "Right-
angle bends in thin strip conductors", J. Appl. Phys. 34(1), 1963, which we
did not read).

Definition: an L-shaped strip of width ``w`` made of a ``w x w`` corner square
and two straight arms of length ``L1`` and ``L2`` measured from the edges of
the corner square, with equipotential arm ends, has resistance
``R = R_s (L1 / w + L2 / w + c)``. ``c`` is the corner's value in squares.

Method: cell-centred five-point finite volumes on a uniform grid of ``n``
cells per width, arms ``ARM`` widths long (the field is uniform to
``exp(-pi ARM)`` at the ends), and Richardson extrapolation. The re-entrant
corner limits convergence to order 4/3 (singularity ``r^(2/3)``), so the
extrapolation uses that exponent and then order 2 for the next term.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ARM = 3
CORNER_LEVELS = (40, 80, 160, 320)


def _l_mask(n, arm):
    size = (1 + arm) * n
    inside = np.zeros((size, size), dtype=bool)
    inside[:, :n] = True  # arm along x: index [ix, iy], iy < n
    inside[:n, :] = True  # arm along y
    return inside


def _assemble(inside, n):
    size = inside.shape[0]
    index = -np.ones(inside.shape, dtype=np.int64)
    index[inside] = np.arange(inside.sum())
    rows, cols, vals = [], [], []
    rhs = np.zeros(int(inside.sum()))
    diag = np.zeros(int(inside.sum()))
    ix, iy = np.nonzero(inside)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        jx, jy = ix + di, iy + dj
        valid = (jx >= 0) & (jx < size) & (jy >= 0) & (jy < size)
        neighbour = np.zeros_like(valid)
        neighbour[valid] = inside[jx[valid], jy[valid]]
        k = index[ix, iy]
        rows.append(k[neighbour])
        cols.append(index[jx[neighbour], jy[neighbour]])
        vals.append(-np.ones(int(neighbour.sum())))
        diag += neighbour
        hot = (jx == size) & (iy < n)  # x-arm end held at 1 V (half-cell distance)
        cold = (jy == size) & (ix < n)  # y-arm end held at 0 V
        diag += 2.0 * (hot | cold)
        rhs += 2.0 * hot
    rows.append(index[ix, iy])
    cols.append(index[ix, iy])
    vals.append(diag)
    matrix = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    return matrix, rhs, index


def l_bend_corner_squares_at(n, arm=ARM):
    """Corner value ``c`` on a grid of ``n`` cells per strip width."""
    inside = _l_mask(n, arm)
    matrix, rhs, index = _assemble(inside, n)
    volts = spl.spsolve(matrix.tocsc(), rhs)
    end = index[inside.shape[0] - 1, :n]
    current = float(np.sum(2.0 * (1.0 - volts[end])))  # per unit sheet conductance
    return 1.0 / current - 2.0 * arm


def right_angle_corner_squares(levels=CORNER_LEVELS):
    """Extrapolated corner value and the evidence: ``(c, {"levels": ..., ...})``.

    Two Richardson steps: exponent 4/3 (corner singularity), then 2.
    """
    values = [l_bend_corner_squares_at(n) for n in levels]
    first = [(2 ** (4 / 3) * fine - coarse) / (2 ** (4 / 3) - 1) for coarse, fine in zip(values, values[1:])]
    second = [(4 * fine - coarse) / 3 for coarse, fine in zip(first, first[1:])]
    evidence = {
        "cells_per_width": list(levels),
        "raw": values,
        "richardson_4_3": first,
        "richardson_4_3_then_2": second,
        "spread_of_last_two": abs(second[-1] - second[-2]),
    }
    return second[-1], evidence
