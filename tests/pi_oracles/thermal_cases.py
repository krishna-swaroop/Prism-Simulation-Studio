"""Committed oracle fixtures of heat conduction in a board's layers.

The materials and dimensions are test inputs chosen here, not engine
defaults: copper near the handbook value for annealed copper, resin and
laminate near FR-4. Every length is a whole number of nanometres so the
engine's integer geometry reproduces it exactly.
"""

from __future__ import annotations

from pathlib import Path

from .export import write_fixture
from .thermal import layered_column_resistance, parallel_conductivity, parallel_trace_conductivity

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "oracles" / "thermal"

K_COPPER = 390.0  # W/mK, test input
K_RESIN = 0.2  # W/mK, through-plane conductivity between copper (test input)

# One column through a mask row, four conductor rows and three
# dielectric rows, top to bottom. Conductor rows carry the copper fraction
# of the column's cell; the other rows their own through-plane k.
COLUMN_ROWS = (
    # kind, thickness m, copper fraction, k W/mK (non-conductor rows)
    ("solder_mask", 25e-6, None, 0.25),
    ("conductor", 35e-6, 1.0, None),
    ("dielectric", 200e-6, None, 0.3),
    ("conductor", 35e-6, 0.4, None),
    ("dielectric", 1000e-6, None, 0.35),
    ("conductor", 35e-6, 0.0, None),
    ("dielectric", 200e-6, None, 0.3),
    ("conductor", 18e-6, 1.0, None),
)
COLUMN_CELL = 1e-3  # m, side of the square column cell

# A 4 x 3 board of 1 mm cells; every cell row holds two traces along
# x at these offsets from the row's lower side (fractions of the cell height
# chosen so the traces touch no y face).
TRACE_CELL = 1e-3
TRACE_GRID = (4, 3)
TRACES = ((100e-6, 120e-6), (550e-6, 180e-6))  # (offset, width), m
TRACE_THICKNESS = 35e-6
K_DIELECTRIC_XY = 0.8  # W/mK, laminate in-plane (test input)


def column_conductivities():
    return [
        parallel_conductivity(f, K_COPPER, K_RESIN) if kind == "conductor" else k
        for kind, _, f, k in COLUMN_ROWS
    ]


def write_column(directory=FIXTURE_DIR):
    area = COLUMN_CELL * COLUMN_CELL
    thickness = [t for _, t, _, _ in COLUMN_ROWS]
    k = column_conductivities()
    resistance = layered_column_resistance(thickness, k, area)
    return write_fixture(
        directory,
        "layered-column",
        columns=[
            {"name": "area_m2", "unit": "m^2"},
            {"name": "resistance_k_per_w", "unit": "K/W"},
            {"name": "specific_resistance_m2k_per_w", "unit": "m^2K/W"},
        ],
        rows=[[area, resistance, resistance * area]],
        parameters={
            "row_kind": {"value": [r[0] for r in COLUMN_ROWS], "unit": "-"},
            "row_thickness": {"value": thickness, "unit": "m"},
            "row_copper_fraction": {"value": [r[2] for r in COLUMN_ROWS], "unit": "-"},
            "row_k": {"value": [r[3] for r in COLUMN_ROWS], "unit": "W/mK"},
            "k_copper": {"value": K_COPPER, "unit": "W/mK"},
            "k_resin": {"value": K_RESIN, "unit": "W/mK"},
            "cell": {"value": COLUMN_CELL, "unit": "m"},
        },
        oracle="pi_oracles.thermal.layered_column_resistance",
        case="layered-column",
        description="Top-to-bottom resistance of one cell column through every stack row.",
        convergence={"method": "closed form", "exact": True},
        notes=(
            "Conductor rows use k_z = f k_cu + (1 - f) k_resin; f is the column cell's copper fraction.",
            "Materials and thicknesses are test inputs, not engine defaults.",
        ),
    )


def trace_coverage():
    return sum(w for _, w in TRACES) / TRACE_CELL


def write_traces(directory=FIXTURE_DIR):
    coverage = trace_coverage()
    along, across = parallel_trace_conductivity(coverage, K_COPPER, K_DIELECTRIC_XY)
    return write_fixture(
        directory,
        "parallel-traces",
        columns=[
            {"name": "coverage", "unit": "-"},
            {"name": "k_along_w_per_mk", "unit": "W/mK"},
            {"name": "k_across_w_per_mk", "unit": "W/mK"},
        ],
        rows=[[coverage, along, across]],
        parameters={
            "cell": {"value": TRACE_CELL, "unit": "m"},
            "grid": {"value": list(TRACE_GRID), "unit": "-"},
            "trace_offset": {"value": [o for o, _ in TRACES], "unit": "m"},
            "trace_width": {"value": [w for _, w in TRACES], "unit": "m"},
            "thickness": {"value": TRACE_THICKNESS, "unit": "m"},
            "k_copper": {"value": K_COPPER, "unit": "W/mK"},
            "k_dielectric": {"value": K_DIELECTRIC_XY, "unit": "W/mK"},
        },
        oracle="pi_oracles.thermal.parallel_trace_conductivity",
        case="parallel-traces",
        description="Effective in-plane conductivity of a row of parallel traces along and across them.",
        convergence={"method": "closed form", "exact": True},
        notes=(
            "Along the traces: c k_cu + (1 - c) k_diel, with c the coverage.",
            "Traces run the full board length along x and touch no y face of their cells.",
            "Materials and dimensions are test inputs, not engine defaults.",
        ),
    )


def generate_all(directory=FIXTURE_DIR):
    """Write every committed thermal fixture; return the written paths."""
    return [*write_column(directory), *write_traces(directory)]
