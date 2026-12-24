"""Committed oracle fixtures of plane-pair impedance and resonances.

The geometry is a 100 x 80 mm plane pair, ports at
(22, 17) and (71, 58) mm, 100 um gap, eps_r 4.3, tan d 0.02, copper
5.8e7 S/m, 160 log-spaced frequencies from 1 MHz to 2 GHz. The engine's case is
the same plane rotated by 27 degrees about the origin; the modal sum is
rotation invariant, so the oracle is evaluated in the unrotated frame and the
engine rotates the geometry and port positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cavity import (
    CircularPort,
    PlanePair,
    SquarePort,
    circular_cavity_resonances,
    rect_cavity_resonances,
    rect_plane_pair_z_circular,
    rect_plane_pair_z_circular_accelerated,
    rect_plane_pair_z_square,
)
from .export import write_fixture

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "oracles" / "ac-pdn"

PLANE_A = 0.100
PLANE_B = 0.080
PORT_XY = ((0.022, 0.017), (0.071, 0.058))
ROTATION_DEG = 27.0
PAIR = PlanePair(d=100e-6, eps_r=4.3, tan_d=0.02, sigma=5.8e7)
F_MIN, F_MAX, F_COUNT = 1e6, 2e9, 160
# Plain sum (square ports, whose series converges fast) and the
# Kummer-accelerated sum (circular ports): terms per direction, and the larger
# count used as truncation evidence.
NMAX = {"square": (3000, 4500), "circular": (2000, 3000)}
PLAIN_NMAX = 3000  # the plain circular-port sum, reported for comparison
CHECK_STRIDE = 20
CIRCLE_RADIUS = 0.040
RESONANCE_COUNT = 10

Z_COLUMNS = [{"name": "freq_hz", "unit": "Hz"}] + [
    {"name": f"{z}_{part}", "unit": "ohm"} for z in ("z11", "z21", "z22") for part in ("re", "im")
]


def frequencies():
    """The sweep shared by the impedance fixtures."""
    return np.geomspace(F_MIN, F_MAX, F_COUNT)


@dataclass(frozen=True)
class ZCase:
    """One impedance fixture: port shape and size."""

    name: str
    shape: str  # "square" or "circular"
    size: float  # patch side or circle radius, metres
    notes: tuple = field(default=())
    model: str = "loss_tangent"

    def ports(self):
        if self.shape == "square":
            return [SquarePort(x, y, self.size) for x, y in PORT_XY]
        return [CircularPort(x, y, self.size) for x, y in PORT_XY]

    def oracle(self):
        return rect_plane_pair_z_square if self.shape == "square" else rect_plane_pair_z_circular_accelerated

    @property
    def nmax(self):
        return NMAX[self.shape][0]

    def evaluate(self, f, nmax=None):
        return self.oracle()(PLANE_A, PLANE_B, self.ports(), PAIR, f, nmax or self.nmax, self.model)

    def parameters(self):
        size_key = "port_side" if self.shape == "square" else "port_radius"
        return {
            "plane_a": {"value": PLANE_A, "unit": "m"},
            "plane_b": {"value": PLANE_B, "unit": "m"},
            "port1_xy": {"value": list(PORT_XY[0]), "unit": "m"},
            "port2_xy": {"value": list(PORT_XY[1]), "unit": "m"},
            "port_shape": {"value": self.shape, "unit": "-"},
            size_key: {"value": self.size, "unit": "m"},
            "gap_d": {"value": PAIR.d, "unit": "m"},
            "eps_r": {"value": PAIR.eps_r, "unit": "-"},
            "tan_d": {"value": PAIR.tan_d, "unit": "-"},
            "sigma": {"value": PAIR.sigma, "unit": "S/m"},
            "loss_model": {"value": self.model, "unit": "-"},
            "plate_thickness": {"value": PAIR.t, "unit": "m (null: thick plates)"},
            "engine_rotation": {"value": ROTATION_DEG, "unit": "deg"},
            "freq": {"value": {"min": F_MIN, "max": F_MAX, "count": F_COUNT, "spacing": "log"}, "unit": "Hz"},
            "nmax": {"value": self.nmax, "unit": "modes per direction"},
        }


Z_CASES = (
    ZCase(
        "rect-circular-ports",
        "circular",
        0.25e-3,
        (
            "Two via ports of radius 0.25 mm on the rotated plane.",
            "The plain 3,000-term sum differs from this converged curve by up to 0.13 dB in Z11 (see convergence.plain_sum_error).",
        ),
    ),
    ZCase(
        "rect-square-ports",
        "square",
        1e-3,
        ("1 mm square patch ports on the rotated plane.",),
    ),
    ZCase(
        "rect-circular-ports-surface-impedance",
        "circular",
        0.25e-3,
        (
            "Same as rect-circular-ports with the consistent loss model (source factor j w mu0 d + 2 Z_s, k^2 = -Z' Y', thick plates).",
            "It differs from the loss_tangent model by up to about 1.7 dB at 1 MHz.",
        ),
        "surface_impedance",
    ),
)

COMMON_NOTES = (
    "Oracle evaluated in the unrotated frame (corner at the origin); the engine case rotates plane and ports by engine_rotation about the origin.",
    "Loss models are defined in pi_oracles.cavity.PlanePair.k2; 'loss_tangent' is k^2 = w^2 mu0 eps0 eps_r (1 - j (tan_d + delta_s / d)) with source factor j w mu0 d.",
    "Columns are Z[i, j] in ohm; Z12 = Z21 by construction.",
)


def _z_rows(f, z):
    return [[fq, z[q, 0, 0].real, z[q, 0, 0].imag, z[q, 1, 0].real, z[q, 1, 0].imag, z[q, 1, 1].real, z[q, 1, 1].imag] for q, fq in enumerate(f)]


def _db_stats(z1, z2):
    diff = np.abs(20 * np.log10(np.abs(z1)) - 20 * np.log10(np.abs(z2)))
    out = {}
    for key, (i, j) in (("z11", (0, 0)), ("z21", (1, 0)), ("z22", (1, 1))):
        out[key] = {"max": float(diff[:, i, j].max()), "p95": float(np.percentile(diff[:, i, j], 95))}
    return out


def truncation_evidence(case: ZCase, z):
    """|dB| between the fixture and a run with more terms; for circular ports also the plain sum's error."""
    n1, n2 = NMAX[case.shape]
    stride = slice(None, None, CHECK_STRIDE)
    f = frequencies()[stride]
    out = {
        "method": f"{case.oracle().__name__} with {n1} vs {n2} terms per direction at every {CHECK_STRIDE}th frequency ({len(f)})",
        "abs_db": _db_stats(z[stride], case.evaluate(f, n2)),
    }
    if case.shape == "circular":
        plain = rect_plane_pair_z_circular(PLANE_A, PLANE_B, case.ports(), PAIR, frequencies(), PLAIN_NMAX, case.model)
        out["plain_sum_error"] = {
            "method": f"plain modal sum with {PLAIN_NMAX} terms against this fixture, all frequencies",
            "abs_db": _db_stats(plain, z),
        }
    return out


def write_z_case(case: ZCase, directory=FIXTURE_DIR):
    f = frequencies()
    z = case.evaluate(f)
    fn = case.oracle()
    return write_fixture(
        directory,
        case.name,
        columns=Z_COLUMNS,
        rows=_z_rows(f, z),
        parameters=case.parameters(),
        oracle=f"{fn.__module__}.{fn.__name__}",
        case=case.name,
        description="Port impedance matrix of a rectangular plane pair, analytic double modal sum"
        + (" with the static part in closed form." if case.shape == "circular" else "."),
        convergence=truncation_evidence(case, z),
        notes=case.notes + COMMON_NOTES,
    )


def write_rect_resonances(directory=FIXTURE_DIR):
    modes = rect_cavity_resonances(PLANE_A, PLANE_B, PAIR.eps_r, RESONANCE_COUNT)
    return write_fixture(
        directory,
        "rect-resonances",
        columns=[{"name": "freq_hz", "unit": "Hz"}, {"name": "m", "unit": "-"}, {"name": "n", "unit": "-"}],
        rows=[[fr, m, n] for fr, m, n in modes],
        parameters={
            "plane_a": {"value": PLANE_A, "unit": "m"},
            "plane_b": {"value": PLANE_B, "unit": "m"},
            "eps_r": {"value": PAIR.eps_r, "unit": "-"},
            "count": {"value": RESONANCE_COUNT, "unit": "-"},
        },
        oracle="pi_oracles.cavity.rect_cavity_resonances",
        case="rect-resonances",
        description="Lossless resonances f_mn of the 100 x 80 mm plane pair.",
        convergence={"method": "closed form", "exact": True},
        notes=("Rotation does not change resonances.",),
    )


def write_circular_resonances(directory=FIXTURE_DIR):
    modes = circular_cavity_resonances(CIRCLE_RADIUS, PAIR.eps_r, RESONANCE_COUNT)
    return write_fixture(
        directory,
        "circular-resonances",
        columns=[{"name": "freq_hz", "unit": "Hz"}, {"name": "n", "unit": "-"}, {"name": "m", "unit": "-"}],
        rows=[[fr, n, m] for fr, n, m in modes],
        parameters={
            "radius": {"value": CIRCLE_RADIUS, "unit": "m"},
            "eps_r": {"value": PAIR.eps_r, "unit": "-"},
            "count": {"value": RESONANCE_COUNT, "unit": "-"},
        },
        oracle="pi_oracles.cavity.circular_cavity_resonances",
        case="circular-resonances",
        description="Lossless resonances of a circular plane pair from the zeros of J_n'.",
        convergence={"method": "closed form (scipy.special.jnp_zeros)", "exact": True},
        notes=(
            "Modes with n >= 1 are doubly degenerate (cos and sin) and listed once.",
        ),
    )


def generate_all(directory=FIXTURE_DIR):
    """Write every committed fixture; return the written paths."""
    paths = []
    for case in Z_CASES:
        paths += write_z_case(case, directory)
    paths += write_rect_resonances(directory)
    paths += write_circular_resonances(directory)
    return paths
