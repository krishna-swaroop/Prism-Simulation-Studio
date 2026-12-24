"""The DC hand-calculation boards.

Every case is one net ``P`` on a two-layer board: a source pad held at 1 V and
a load pad drawing 1 A, both equipotential (the engine's ``ideal-pad``
terminal contact). The expected load drop is ``I R + I R_pin`` where ``R`` is
the closed-form resistance between the facing edges of the two pads and
``R_pin`` the engine's source pin resistance (1 uOhm, recorded in every
result). Dimensions are millimetres in the KiCad board frame; formulas use SI.

Copper: conductivity 5.8e7 S/m at 20 C (the engine default, which the run
records), 35 um on both layers, 1.51 mm core (mid-plane separation 1.545 mm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pi_oracles.corner import right_angle_corner_squares
from pi_oracles.resistance import strip_resistance, two_contact_spreading_resistance

from .kicad import COPPER_T_MM, CORE_T_MM, Arc, Board, Pad, Segment, Via, Zone

SIGMA = 5.8e7
RHO = 1.0 / SIGMA
T = COPPER_T_MM * 1e-3
RS = RHO / T
CURRENT_A = 1.0
RAIL_V = 1.0
PIN_OHM = 1e-6
MM = 1e-3
ZONE_MIN_THICKNESS = 0.02  # KiCad rounds convex fill corners to half of this


@dataclass
class DcCase:
    """A board, what to drive it with, and what the answer must be."""

    name: str
    description: str
    board: Board
    source: str
    load: str
    probes: tuple = ()
    plating_um: float | None = None
    tolerance: float = 0.01
    tolerance_basis: str = ""
    expected: dict = field(default_factory=dict)  # filled by the case builder

    def setup(self) -> dict:
        """The ``prism.sim.setup`` a0 document for this case."""
        terminals = [{"id": ref, "positive": [f"main:{ref}.1"], "reference": []} for ref in (self.source, self.load, *self.probes)]
        settings = {
            "mesh": {"adaptive": True, "convergence_tolerance": 0.001, "max_adaptive_passes": 30},
            "lowering": {"chord_tolerance_um": 0.5},
            "terminals": {"contact": "ideal-pad", "source_pin_resistance_ohm": PIN_OHM},
            "outputs": {"via_currents": True},
        }
        if self.plating_um is not None:
            settings["vias"] = {"plating_um": self.plating_um, "pad_to_barrel": "annular-ring"}
        return {
            "schema": "prism.sim.setup",
            "version": "a0",
            "name": self.name,
            "bundle": {"board_id": "main"},
            "rails": [{"id": "p", "net": "main:P", "voltage_v": RAIL_V}],
            "terminals": terminals,
            "sources": [{"id": "source", "rail": "p", "terminal": self.source}],
            "loads": [{"id": "load", "rail": "p", "terminal": self.load, "current_a": CURRENT_A, "distribution": "uniform"}],
            "converters": [],
            "probes": [{"id": ref, "terminal": ref} for ref in self.probes],
            "analyses": [{"id": "dc", "kind": "dc-drop", "rails": ["p"], "settings": settings}],
        }


def _drop(resistance_ohm):
    return CURRENT_A * (resistance_ohm + PIN_OHM)


def _expect(resistance_ohm, formula, source, oracle, oracle_status, parameters, **extra):
    out = {
        "resistance_ohm": resistance_ohm,
        "load_drop_v": _drop(resistance_ohm),
        "formula": formula,
        "source": source,
        "oracle": oracle,
        "oracle_status": oracle_status,
        "parameters": parameters,
    }
    out.update(extra)
    return out


ENGINE_BASIS = (
    "engine part: adaptive cut-cell mesh run to a 0.1 % drop-change stop "
    "(sim-adr-0019 reports 0.02-0.3 % on its exact yardstick cases at that level)"
)


def track_straight() -> DcCase:
    w, gap, pad_len = 0.25, 20.0, 1.0
    x1 = 100.0 + pad_len + gap
    board = Board("track-straight", (95.0, 95.0, x1 + 5.0, 105.0))
    board.pads = [Pad("J1", "P", 100.0, 100.0, pad_len, w), Pad("J2", "P", x1, 100.0, pad_len, w)]
    board.segments = [Segment((100.0, 100.0), (x1, 100.0), w, "P")]
    r = strip_resistance(RHO, gap * MM, w * MM, T)
    case = DcCase(
        "track-straight",
        "0.25 mm track, 20 mm between pads as wide as the track (the round track ends lie inside the pads)",
        board, "J1", "J2",
        tolerance_basis="closed form exact for this geometry (the copper between the pad edges is a w x L rectangle); " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r, "R = rho L / (w t)", "Ohm's law",
        "pi_oracles.resistance.strip_resistance", "verified",
        {"length_mm": gap, "width_mm": w, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
    )
    return case


def track_arc() -> DcCase:
    w, rc, pad_len = 0.25, 10.0, 1.0
    cx, cy = 110.0, 100.0
    board = Board("track-arc", (95.0, 85.0, 125.0, 106.0))
    board.pads = [Pad("J1", "P", cx - rc, cy + pad_len / 2, w, pad_len), Pad("J2", "P", cx + rc, cy + pad_len / 2, w, pad_len)]
    board.arcs = [Arc((cx - rc, cy), (cx, cy - rc), (cx + rc, cy), w, "P")]
    r1, r2 = (rc - w / 2) * MM, (rc + w / 2) * MM
    r = RHO * math.pi / (T * math.log(r2 / r1))
    centreline = strip_resistance(RHO, math.pi * rc * MM, w * MM, T)
    case = DcCase(
        "track-arc",
        "0.25 mm semicircular arc track, centreline radius 10 mm, ends on pads as wide as the track whose inner edges are radial",
        board, "J1", "J2",
        tolerance_basis="closed form exact for an annular sector with radial equipotential ends; the arc is lowered "
        "with a 0.5 um chord tolerance (area error < 1e-4); " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r, "R = rho theta / (t ln(r2 / r1)), theta = pi, r1,2 = Rc -/+ w/2", "Laplace's equation in polar coordinates (azimuthal current)",
        "pi_handcalc.dc_cases.track_arc (annular sector); centreline form pi_oracles.resistance.strip_resistance", "derived",
        {"centreline_radius_mm": rc, "width_mm": w, "sweep_deg": 180.0, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
        centreline_resistance_ohm=centreline,
    )
    return case


def corner() -> DcCase:
    w, arm = 2.0, 10.0
    x0, y0 = 106.0, 100.0  # left end of the horizontal arm, top edge of the strip
    cx = x0 + 4.0 + arm  # corner square x in [cx, cx + w]
    ylow = y0 + w + arm + 4.0
    outline = ((x0, y0), (cx + w, y0), (cx + w, ylow), (cx, ylow), (cx, y0 + w), (x0, y0 + w))
    board = Board("corner", (x0 - 5.0, y0 - 5.0, cx + w + 5.0, ylow + 5.0))
    board.pads = [Pad("J1", "P", x0 + 2.0, y0 + w / 2, 4.0, w + 0.4), Pad("J2", "P", cx + w / 2, ylow - 2.0, w + 0.4, 4.0)]
    board.zones = [Zone("P", outline, min_thickness=ZONE_MIN_THICKNESS)]
    c, evidence = right_angle_corner_squares()
    squares = 2 * arm / w + c
    case = DcCase(
        "corner",
        "2 mm wide L-shaped zone with a sharp right-angle bend, 10 mm arms from the corner square to each pad edge",
        board, "J1", "J2", tolerance=0.01,
        tolerance_basis="corner value converged to 1e-7 squares; KiCad rounds the outer fill corner to 0.01 mm "
        "(0.005 w, effect ~ (r/w)^2); the re-entrant corner is a field singularity the adaptive mesh must refine; " + ENGINE_BASIS,
    )
    case.expected = _expect(
        RS * squares, "R = R_s (L1/w + L2/w + c), c = corner value in squares", "converged finite differences (pi_oracles.corner); "
        "the often quoted 'about 0.56 of a square' is confirmed as 0.5587",
        "pi_oracles.corner.right_angle_corner_squares", "numerical, converged",
        {"width_mm": w, "arm_mm": arm, "corner_squares": c, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
        corner_evidence=evidence,
    )
    return case


def barrel_ohm(drill_mm, plating_um, length_m, rho=RHO):
    """Plated barrel from the finished-hole radius outward: ``rho L / (pi ((r + tp)^2 - r^2))``."""
    r, tp = drill_mm / 2 * MM, plating_um * 1e-6
    return rho * length_m / (math.pi * ((r + tp) ** 2 - r**2))


def via_local_ohm(width_mm, radius_mm):
    """Excess resistance of a via contact circle on a strip's centreline, per copper layer.

    Point source in an insulated strip of width ``w``: images every ``w``
    across give ``phi = -(I R_s / 2 pi) ln|2 sinh(pi z / w)|``, so the contact
    circle of radius ``a`` sits ``(R_s / 2 pi) ln(w / (2 pi a))`` above the
    linear far field extrapolated to the via centre. Errors are O((a/w)^2),
    and an insulated strip end at distance e adds O(exp(-4 pi e / w)).
    """
    return RS / (2 * math.pi) * math.log(width_mm / (2 * math.pi * radius_mm))


def ladder(lead_top, lead_bottom, segment, rung, count):
    """Solve the two-rail ladder; return (resistance, rung currents for 1 A).

    Top rail nodes 0..n-1, bottom rail nodes n..2n-1; the source drives the
    top lead into top node 0, the load leaves through the bottom lead from
    bottom node n-1. Solved as a conductance matrix with the source end
    grounded through its lead and 1 A drawn at the far end of the bottom lead.
    """
    n = 2 * count + 1  # last node: far end of the bottom lead (load pad edge)
    g = np.zeros((n, n))

    def link(a, b, ohm):
        g[a, a] += 1 / ohm
        g[b, b] += 1 / ohm
        g[a, b] -= 1 / ohm
        g[b, a] -= 1 / ohm

    g[0, 0] += 1 / lead_top  # source pad edge held at 0 V through the top lead
    for k in range(count - 1):
        link(k, k + 1, segment)
        link(count + k, count + k + 1, segment)
    for k in range(count):
        link(k, count + k, rung)
    link(2 * count - 1, n - 1, lead_bottom)
    rhs = np.zeros(n)
    rhs[n - 1] = -1.0
    v = np.linalg.solve(g, rhs)
    currents = [(v[k] - v[count + k]) / rung for k in range(count)]
    return float(-v[n - 1]), [float(c) for c in currents]


def via_ladder() -> DcCase:
    w, drill, size, pitch, count, plating_um = 3.0, 0.3, 0.6, 5.0, 4, 20.0
    y, first = 100.0, 110.0
    xs = [first + pitch * k for k in range(count)]
    top_end, bottom_start = xs[-1] + w, xs[0] - w
    j2x = xs[-1] + 10.0
    board = Board("via-ladder", (95.0, 95.0, j2x + 5.0, 105.0))
    board.pads = [Pad("J1", "P", 100.0, y, 2.0, w), Pad("J2", "P", j2x, y, 2.0, w, layer="B.Cu")]
    board.segments = [Segment((100.0, y), (top_end, y), w, "P"), Segment((bottom_start, y), (j2x, y), w, "P", layer="B.Cu")]
    board.vias = [Via(x, y, size, drill, "P") for x in xs]
    length_m = (CORE_T_MM + COPPER_T_MM) * MM
    rung = barrel_ohm(drill, plating_um, length_m) + 2 * via_local_ohm(w, drill / 2)
    lead_top = RS * (xs[0] - 101.0) / w
    lead_bottom = RS * (j2x - 1.0 - xs[-1]) / w
    r, currents = ladder(lead_top, lead_bottom, RS * pitch / w, rung, count)
    case = DcCase(
        "via-ladder",
        "Layer change through a row of four vias (0.3 mm drill, 5 mm pitch) between two overlapping 3 mm tracks: "
        "source on the top track, load on the bottom one",
        board, "J1", "J2", plating_um=plating_um, tolerance=0.02,
        tolerance_basis="ladder model neglects O((a/w)^2) terms and the equipotential via circle's distortion of the "
        "through-current (about 2 pi (a/w)^2 = 1.6 % of a square per crossing, < 0.6 % of the total); barrel length "
        "is the copper mid-plane separation (engine convention, sim-adr-0019); " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r, "two-rail resistive ladder: rails R_s p / w, leads R_s L / w, rungs R_barrel + 2 (R_s / 2 pi) ln(w / (2 pi a)); "
        "R_barrel = rho h / (pi ((r + t_p)^2 - r^2))",
        "hand calculation; via contact term from the strip's point-source Green's function (method of images)",
        "pi_handcalc.dc_cases.ladder", "derived",
        {"width_mm": w, "drill_mm": drill, "pitch_mm": pitch, "vias": count, "plating_um": plating_um,
         "barrel_length_mm": length_m / MM, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO,
         "barrel_ohm": barrel_ohm(drill, plating_um, length_m), "via_local_ohm_per_layer": via_local_ohm(w, drill / 2)},
        via_currents_a=currents,
    )
    return case


def plane_spreading() -> DcCase:
    a, b, r0 = 40.0, 30.0, 1.0
    x0, y0 = 100.0, 100.0
    c1, c2 = (10.0, 12.0), (30.0, 18.0)
    board = Board("plane-spreading", (x0 - 5.0, y0 - 5.0, x0 + a + 5.0, y0 + b + 5.0))
    board.pads = [
        Pad("J1", "P", x0 + c1[0], y0 + c1[1], 2 * r0, 2 * r0, shape="circle"),
        Pad("J2", "P", x0 + c2[0], y0 + c2[1], 2 * r0, 2 * r0, shape="circle"),
    ]
    board.zones = [Zone("P", ((x0, y0), (x0 + a, y0), (x0 + a, y0 + b), (x0, y0 + b)), min_thickness=ZONE_MIN_THICKNESS)]
    r = two_contact_spreading_resistance(RHO, T, a * MM, b * MM, (c1[0] * MM, c1[1] * MM), (c2[0] * MM, c2[1] * MM), r0 * MM)
    case = DcCase(
        "plane-spreading",
        "40 x 30 mm plane, two 2 mm round pads 21 mm apart (insulated edges)",
        board, "J1", "J2",
        tolerance_basis="oracle exact for circle-averaged contacts; the engine's pads are equipotential circles, which "
        "differ by terms of order (r0/d)^2 in the interaction with the other contact and the edge images (d >= 10 mm); " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r, "R = R_s [G(1,1) + G(2,2) - 2 G(1,2)], G = Neumann Green's function of the rectangle, circle-averaged",
        "method of images (pi_oracles.resistance)", "pi_oracles.resistance.two_contact_spreading_resistance", "verified",
        {"a_mm": a, "b_mm": b, "contact_1_mm": list(c1), "contact_2_mm": list(c2), "contact_radius_mm": r0, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
    )
    return case


def uniform_sheet() -> DcCase:
    length, width, pad_len = 28.0, 10.0, 4.0
    x0, y0 = 102.0, 100.0
    x1 = x0 + 2 * pad_len + length
    board = Board("uniform-sheet", (x0 - 5.0, y0 - 5.0, x1 + 5.0, y0 + width + 5.0))
    board.pads = [
        Pad("J1", "P", x0 + pad_len / 2, y0 + width / 2, pad_len, width + 0.4),
        Pad("J2", "P", x1 - pad_len / 2, y0 + width / 2, pad_len, width + 0.4),
    ]
    board.zones = [Zone("P", ((x0, y0), (x1, y0), (x1, y0 + width), (x0, y0 + width)), min_thickness=ZONE_MIN_THICKNESS)]
    r = strip_resistance(RHO, length * MM, width * MM, T)
    case = DcCase(
        "uniform-sheet",
        "10 mm wide plane between two pads spanning its full width, 28 mm apart (2.8 squares)",
        board, "J1", "J2",
        tolerance_basis="closed form exact (pads cover the full width, so the field is uniform); " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r, "R = R_s L / w", "Ohm's law", "pi_oracles.resistance.strip_resistance", "verified",
        {"length_mm": length, "width_mm": width, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
    )
    return case


def series_tracks() -> DcCase:
    w1, l1, w2, l2 = 0.25, 10.0, 0.5, 10.5
    j1x, tpx = 100.0, 111.0
    j2x = tpx + 0.5 + l2 + 0.5
    board = Board("series-tracks", (95.0, 95.0, j2x + 5.0, 105.0))
    board.pads = [
        Pad("J1", "P", j1x, 100.0, 1.0, w1),
        Pad("TP1", "P", tpx, 100.0, 1.0, 1.0),
        Pad("J2", "P", j2x, 100.0, 1.0, w2),
    ]
    board.segments = [Segment((j1x, 100.0), (tpx, 100.0), w1, "P"), Segment((tpx, 100.0), (j2x, 100.0), w2, "P")]
    r1 = strip_resistance(RHO, l1 * MM, w1 * MM, T)
    r2 = strip_resistance(RHO, l2 * MM, w2 * MM, T)
    case = DcCase(
        "series-tracks",
        "0.25 mm x 10 mm and 0.5 mm x 10.5 mm tracks in series through a 1 mm test pad (probed)",
        board, "J1", "J2", probes=("TP1",),
        tolerance_basis="closed form exact if the probed test pad is an equipotential terminal like the source and "
        "load pads; " + ENGINE_BASIS,
    )
    case.expected = _expect(
        r1 + r2, "R = rho L1 / (w1 t) + rho L2 / (w2 t)", "Ohm's law, series", "pi_oracles.resistance.strip_resistance", "verified",
        {"length_1_mm": l1, "width_1_mm": w1, "length_2_mm": l2, "width_2_mm": w2, "thickness_um": COPPER_T_MM * 1e3, "rho_ohm_m": RHO},
        probe_voltages_v={"TP1": RAIL_V - CURRENT_A * (PIN_OHM + r1)},
    )
    return case


DC_CASES = (track_straight, track_arc, corner, via_ladder, plane_spreading, uniform_sheet, series_tracks)
