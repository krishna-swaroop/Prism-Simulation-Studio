"""Committed oracle fixtures for the PEEC partial-inductance kernels.

Bars, parallel filaments and via barrels, and the pair sets the kernel tests
run against. Regenerate with ``cd tests && uv run python -m
pi_oracles``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .export import write_fixture
from .inductance import bar_self_inductance, filament_mutual_inductance, grover_aligned_filaments
from .peec import box_pair_quadrature, coaxial_barrel_mutual, disjoint_barrel_mutual

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "oracles" / "peec-loop"

MM = 1e-3
UM = 1e-6
H = {"unit": "H"}
M = {"unit": "m"}

# One plated via segment between two planes.
BARREL_LENGTH = 0.15 * MM
BARREL_RADII = (0.075 * MM, 0.1 * MM)

BOX_COLUMNS = [{"name": f"{body}_{axis}{end}", **M} for body in "ab" for axis in "xyz" for end in "01"] + [{"name": "mutual_h", **H}]
BARREL_COLUMNS = [{"name": f"{body}_{key}", **M} for body in "ab" for key in ("cx", "cy", "z0", "z1", "ri", "ro")] + [
    {"name": "mutual_h", **H}
]


def _box(x, y, z):
    return (tuple(x), tuple(y), tuple(z))


# (label, box a, box b); current along x, extents in metres.
BOX_CASES = (
    ("bar self, unit cube", _box((0, MM), (0, MM), (0, MM)), _box((0, MM), (0, MM), (0, MM))),
    ("bar self, 10 x 1 x 0.035 mm track", _box((0, 10 * MM), (0, MM), (0, 35 * UM)), _box((0, 10 * MM), (0, MM), (0, 35 * UM))),
    ("bars, separated", _box((0, 2 * MM), (0, MM), (0, MM)), _box((0, 2 * MM), (3 * MM, 4 * MM), (0, 0.5 * MM))),
    ("bars, overlapping", _box((0, 2 * MM), (0, MM), (0, MM)), _box((MM, 3 * MM), (0.5 * MM, 1.5 * MM), (0.2 * MM, 0.7 * MM))),
    ("bars, face to face", _box((0, MM), (0, MM), (0, 35 * UM)), _box((0, MM), (MM, 2 * MM), (0, 35 * UM))),
    ("sheet self, square", _box((0, MM), (0, MM), (0, 0)), _box((0, MM), (0, MM), (0, 0))),
    ("sheet self, 0.5 x 2 mm", _box((0, 0.5 * MM), (0, 2 * MM), (0, 0)), _box((0, 0.5 * MM), (0, 2 * MM), (0, 0))),
    ("sheets coplanar, side by side", _box((0, MM), (0, MM), (0, 0)), _box((0, MM), (MM, 2 * MM), (0, 0))),
    ("sheets coplanar, end to end", _box((0, MM), (0, MM), (0, 0)), _box((MM, 2 * MM), (0, MM), (0, 0))),
    ("sheets coplanar, corner touch", _box((0, MM), (0, MM), (0, 0)), _box((MM, 2 * MM), (MM, 2 * MM), (0, 0))),
    ("sheets coplanar, overlapping", _box((0, MM), (0, MM), (0, 0)), _box((0.4 * MM, 1.3 * MM), (0.5 * MM, 1.2 * MM), (0, 0))),
    ("sheets stacked", _box((0, MM), (0, MM), (0, 0)), _box((0, MM), (0, MM), (0.2 * MM, 0.2 * MM))),
    ("sheets stacked, offset", _box((0, MM), (0, MM), (0, 0)), _box((0.3 * MM, 2 * MM), (0.6 * MM, 0.9 * MM), (0.1 * MM, 0.1 * MM))),
    ("sheet across sheet (thin in z vs thin in y)", _box((0, MM), (0, MM), (0, 0)), _box((0, MM), (0.5 * MM, 0.5 * MM), (-0.5 * MM, 0.5 * MM))),
    ("bar and sheet, sheet on bar top", _box((0, MM), (0, MM), (0, 35 * UM)), _box((0, MM), (0, MM), (35 * UM, 35 * UM))),
    ("bar and sheet, sheet inside bar", _box((0, MM), (0, MM), (0, 35 * UM)), _box((0.2 * MM, 0.9 * MM), (0.1 * MM, 0.6 * MM), (20 * UM, 20 * UM))),
    ("bar and sheet, separated", _box((0, 2 * MM), (0, MM), (0, 0.1 * MM)), _box((MM, 3 * MM), (-MM, 0.5 * MM), (0.4 * MM, 0.4 * MM))),
    ("bar and filament, outside", _box((0, MM), (0, MM), (0, 0.2 * MM)), _box((0, MM), (1.5 * MM, 1.5 * MM), (0.1 * MM, 0.1 * MM))),
    ("bar and filament, on the face", _box((0, MM), (0, MM), (0, 0.2 * MM)), _box((0, MM), (0.5 * MM, 0.5 * MM), (0.2 * MM, 0.2 * MM))),
    ("bar and filament, through the bar", _box((0, MM), (0, MM), (0, 0.2 * MM)), _box((-0.5 * MM, 2 * MM), (0.3 * MM, 0.3 * MM), (0.1 * MM, 0.1 * MM))),
    ("sheet and filament, in the sheet", _box((0, MM), (0, MM), (0, 0)), _box((0.2 * MM, 0.7 * MM), (0.4 * MM, 0.4 * MM), (0, 0))),
    ("sheet and filament, on the sheet edge", _box((0, MM), (0, MM), (0, 0)), _box((0, MM), (MM, MM), (0, 0))),
    ("sheet and filament, above", _box((0, MM), (0, MM), (0, 0)), _box((0, 2 * MM), (0.5 * MM, 0.5 * MM), (0.3 * MM, 0.3 * MM))),
    ("filaments, parallel offset spans", _box((0, MM), (0, 0), (0, 0)), _box((0.5 * MM, 3 * MM), (0.2 * MM, 0.2 * MM), (0.1 * MM, 0.1 * MM))),
    ("filaments, collinear end to end", _box((0, MM), (0, 0), (0, 0)), _box((MM, 3 * MM), (0, 0), (0, 0))),
    ("filaments, collinear with gap", _box((0, MM), (0, 0), (0, 0)), _box((1.5 * MM, 3 * MM), (0, 0), (0, 0))),
    ("bars, far (R/s about 30)", _box((0, MM), (0, MM), (0, MM)), _box((20 * MM, 21 * MM), (20 * MM, 21 * MM), (5 * MM, 6 * MM))),
)

FILAMENTS_ALIGNED = ((1 * MM, 0.01 * MM), (1 * MM, 0.1 * MM), (1 * MM, 1 * MM), (1 * MM, 10 * MM), (10 * MM, 0.035 * MM), (0.1 * MM, 2 * MM))
FILAMENTS_GENERAL = (((0.0, MM), (0.5 * MM, 3 * MM), 0.2 * MM), ((0.0, MM), (2 * MM, 5 * MM), 0.5 * MM), ((0.0, 4 * MM), (MM, 2 * MM), 0.05 * MM))


def _cyl(cx, cy, z0, z1, ri, ro):
    return (cx, cy, z0, z1, ri, ro)


L3 = BARREL_LENGTH
RI, RO = BARREL_RADII
# (label, barrel a, barrel b); radius 0 is a vertical filament.
COAXIAL_CASES = (
    ("via segment, self", _cyl(0, 0, 0, L3, RI, RO), _cyl(0, 0, 0, L3, RI, RO)),
    ("via segment and the next, end to end", _cyl(0, 0, 0, L3, RI, RO), _cyl(0, 0, L3, 2 * L3, RI, RO)),
    ("thin tube self", _cyl(0, 0, 0, 1.6 * MM, 0.15 * MM, 0.15 * MM), _cyl(0, 0, 0, 1.6 * MM, 0.15 * MM, 0.15 * MM)),
    ("solid wire self", _cyl(0, 0, 0, MM, 0, 0.1 * MM), _cyl(0, 0, 0, MM, 0, 0.1 * MM)),
    ("annuli, overlapping spans, different radii", _cyl(0, 0, 0, 0.5 * MM, 0.1 * MM, 0.125 * MM), _cyl(0, 0, 0.2 * MM, 0.9 * MM, 0.05 * MM, 0.11 * MM)),
    ("tubes, stacked with gap", _cyl(0, 0, 0, 0.3 * MM, 0.1 * MM, 0.1 * MM), _cyl(0, 0, 0.335 * MM, 0.8 * MM, 0.1 * MM, 0.1 * MM)),
    ("tube inside annulus, same span", _cyl(0, 0, 0, 0.4 * MM, 0.06 * MM, 0.06 * MM), _cyl(0, 0, 0, 0.4 * MM, 0.08 * MM, 0.12 * MM)),
    ("filament on the axis of a solid wire", _cyl(0, 0, -0.2 * MM, 0.6 * MM, 0, 0), _cyl(0, 0, 0, 0.5 * MM, 0, 0.1 * MM)),
)
DISJOINT_CASES = (
    ("barrels, D = 1.25 (ro_a + ro_b)", _cyl(0, 0, 0, L3, RI, RO), _cyl(0.25 * MM, 0, 0, L3, RI, RO)),
    ("barrels, D = 1.5 (ro_a + ro_b), offset spans", _cyl(0, 0, 0, 0.5 * MM, RI, RO), _cyl(0.3 * MM * 0.6, 0.3 * MM * 0.8, 0.3 * MM, 1.2 * MM, RI, RO)),
    ("tube and annulus, 1 mm pitch", _cyl(0, 0, 0, 1.6 * MM, 0.15 * MM, 0.15 * MM), _cyl(MM, 0, 0, 1.6 * MM, 0.1 * MM, 0.125 * MM)),
    ("barrels, 3 mm apart, stacked spans", _cyl(0, 0, 0, 0.8 * MM, RI, RO), _cyl(0, 3 * MM, 0.8 * MM, 1.6 * MM, RI, RO)),
    ("vertical filament beside a solid wire", _cyl(0, 0, 0, MM, 0, 0.1 * MM), _cyl(0.15 * MM, 0, -0.2 * MM, 0.7 * MM, 0, 0)),
)
DISJOINT_RULES = ((24, 96), (32, 128))


def _span(c):
    return (c[2], c[3])


def _radii(c):
    return (c[4], c[5])


def write_bars(directory=FIXTURE_DIR):
    bars = ((MM, MM, MM), (10 * MM, MM, 35 * UM), (MM, 0.2 * MM, 35 * UM))
    return write_fixture(
        directory,
        "bar-self",
        columns=[{"name": "length", **M}, {"name": "width", **M}, {"name": "thickness", **M}, {"name": "self_h", **H}],
        rows=[[*b, bar_self_inductance(*b)] for b in bars],
        parameters={"bars": {"value": [list(b) for b in bars], "unit": "m"}, "mu0": {"value": 4e-7 * np.pi, "unit": "H/m"}},
        oracle="pi_oracles.inductance.bar_self_inductance",
        case="bar-self",
        description="Self partial inductance of rectangular bars (Hoer-Love closed form); row 1 is a 1 mm cube.",
        convergence={"method": "closed form", "exact": True},
    )


def write_filaments(directory=FIXTURE_DIR):
    rows = [[0.0, length, 0.0, length, d, grover_aligned_filaments(length, d)] for length, d in FILAMENTS_ALIGNED]
    rows += [[*s1, *s2, d, filament_mutual_inductance(d, s1, s2)] for s1, s2, d in FILAMENTS_GENERAL]
    cols = ["a0", "a1", "b0", "b1", "distance"]
    return write_fixture(
        directory,
        "parallel-filaments",
        columns=[{"name": c, **M} for c in cols] + [{"name": "mutual_h", **H}],
        rows=rows,
        parameters={"aligned": {"value": [list(p) for p in FILAMENTS_ALIGNED], "unit": "m"}, "general": {"value": [[*a, *b, d] for a, b, d in FILAMENTS_GENERAL], "unit": "m"}},
        oracle="pi_oracles.inductance.grover_aligned_filaments; pi_oracles.inductance.filament_mutual_inductance",
        case="parallel-filaments",
        description="Mutual inductance of two parallel filaments: Grover's aligned form (first rows), Campbell's general spans (last rows).",
        convergence={"method": "closed form", "exact": True},
    )


def _barrel_parameters(cases):
    return {"cases": {"value": [[label, list(a), list(b)] for label, a, b in cases], "unit": "m"}}


def write_barrel(directory=FIXTURE_DIR):
    cases = COAXIAL_CASES[:2]
    rows = [[*a, *b, coaxial_barrel_mutual(_span(a), _radii(a), _span(b), _radii(b))] for _, a, b in cases]
    return write_fixture(
        directory,
        "barrel",
        columns=BARREL_COLUMNS,
        rows=rows,
        parameters=_barrel_parameters(cases),
        oracle="pi_oracles.peec.coaxial_barrel_mutual",
        case="barrel",
        description="Via barrel (annulus, uniform axial current) self and adjacent-segment mutual partial inductance.",
        convergence={"method": "adaptive quadrature, relative tolerance 1e-12 per level"},
        notes=("The two segments are stacked end to end on one axis.",),
    )


def write_box_pairs(directory=FIXTURE_DIR):
    rows = [[*(v for ext in a for v in ext), *(v for ext in b for v in ext), box_pair_quadrature(a, b)] for _, a, b in BOX_CASES]
    return write_fixture(
        directory,
        "box-pairs",
        columns=BOX_COLUMNS,
        rows=rows,
        parameters={"cases": {"value": [[label, [list(e) for e in a], [list(e) for e in b]] for label, a, b in BOX_CASES], "unit": "m"}},
        oracle="pi_oracles.peec.box_pair_quadrature",
        case="box-pairs",
        description="Mutual partial inductance of parallel bars, sheets and filaments (current along x) by adaptive quadrature.",
        convergence={"method": "scipy.integrate.quad, relative tolerance 1e-12 per level; checked against the Hoer-Love closed form for solid bars in L1"},
        notes=("A zero y or z extent is a sheet; two zero extents a filament.", "Row labels are in parameters.cases, in row order."),
    )


def _disjoint(a, b, rule):
    return disjoint_barrel_mutual(a[:2], _span(a), _radii(a), b[:2], _span(b), _radii(b), *rule)


def write_barrel_pairs(directory=FIXTURE_DIR):
    rows, spread = [], 0.0
    for _, a, b in COAXIAL_CASES[2:]:
        rows.append([*a, *b, coaxial_barrel_mutual(_span(a), _radii(a), _span(b), _radii(b))])
    for _, a, b in DISJOINT_CASES:
        v1, v2 = (_disjoint(a, b, rule) for rule in DISJOINT_RULES)
        spread = max(spread, abs(v1 / v2 - 1))
        rows.append([*a, *b, v2])
    cases = COAXIAL_CASES[2:] + DISJOINT_CASES
    return write_fixture(
        directory,
        "barrel-pairs",
        columns=BARREL_COLUMNS,
        rows=rows,
        parameters=_barrel_parameters(cases),
        oracle="pi_oracles.peec.coaxial_barrel_mutual; pi_oracles.peec.disjoint_barrel_mutual",
        case="barrel-pairs",
        description="Mutual partial inductance of vertical barrels and filaments (radius 0): coaxial rows first, then disjoint cross-sections.",
        convergence={"method": "coaxial: adaptive quadrature 1e-12 per level; disjoint: tensor rule (Gauss-Legendre x trapezoid) refined", "rules": [list(r) for r in DISJOINT_RULES], "disjoint_max_relative_change": spread},
        notes=("Row labels are in parameters.cases, in row order.",),
    )


def generate_all(directory=FIXTURE_DIR):
    """Write every PEEC kernel fixture; return the written paths."""
    paths = []
    for writer in (write_bars, write_filaments, write_barrel, write_box_pairs, write_barrel_pairs):
        paths += writer(directory)
    return paths
