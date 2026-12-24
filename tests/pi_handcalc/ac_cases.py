"""Plane-pair and mounted-capacitor boards: fixtures only.

The AC and decoupling engines do not exist yet, so these cases carry a board,
a bundle and closed-form expected values but no setup and no engine run.
Ports are pairs of one-pad terminals at the same point: a round pad on the
top plane (``Pn``) and one on the bottom plane (``PnR``), so the planes have
no antipads and the plate area is the zone fill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pi_oracles.cases import PAIR, PLANE_A, PLANE_B, PORT_XY
from pi_oracles.cavity import rect_cavity_resonances
from pi_oracles.circuits import series_rlc_impedance
from pi_oracles.constants import EPS0

from .kicad import Board, Dielectric, Keepout, Pad, Segment, Via, Zone

MM = 1e-3
ZONE_MIN_THICKNESS = 0.02
PORT_RADIUS_MM = 0.25


@dataclass
class AcCase:
    name: str
    description: str
    board: Board
    tolerance: float = 0.0
    tolerance_basis: str = "no engine is judged on this value: the board is geometry for engine tests"
    expected: dict = field(default_factory=dict)


def _ports(x0, y0, points, start=1):
    pads = []
    for k, (px, py) in enumerate(points, start=start):
        d = 2 * PORT_RADIUS_MM
        pads.append(Pad(f"P{k}", "VDD", x0 + px, y0 + py, d, d, shape="circle"))
        pads.append(Pad(f"P{k}R", "GND", x0 + px, y0 + py, d, d, shape="circle", layer="B.Cu"))
    return pads


def _planes(x0, y0, a, b):
    rect = ((x0, y0), (x0 + a, y0), (x0 + a, y0 + b), (x0, y0 + b))
    return [Zone("VDD", rect, "F.Cu", ZONE_MIN_THICKNESS), Zone("GND", rect, "B.Cu", ZONE_MIN_THICKNESS)]


def _plane_values(a_m, b_m, d_m, eps_r):
    modes = rect_cavity_resonances(a_m, b_m, eps_r, 6)
    return {
        "capacitance_f": EPS0 * eps_r * a_m * b_m / d_m,
        "first_resonance_hz": modes[0][0],
        "resonances": [{"f_hz": f, "m": m, "n": n} for f, m, n in modes],
    }


def plane_pair() -> AcCase:
    a, b, d = PLANE_A / MM, PLANE_B / MM, PAIR.d / MM
    x0, y0 = 100.0, 100.0
    board = Board("plane-pair", (x0 - 5.0, y0 - 5.0, x0 + a + 5.0, y0 + b + 5.0), core_mm=d, eps_r=PAIR.eps_r, tan_d=PAIR.tan_d)
    board.pads = _ports(x0, y0, [(px / MM, py / MM) for px, py in PORT_XY])
    board.zones = _planes(x0, y0, a, b)
    case = AcCase(
        "plane-pair",
        "100 x 80 mm plane pair, 100 um dielectric (eps_r 4.3, tan d 0.02), two 0.25 mm radius ports at the oracle's "
        "positions, axis-aligned (the oracle case rotates the same plane by 27 degrees in the engine frame)",
        board,
        tolerance_basis="cavity model: compared by the plane_pair_tests of src/ac-cell",
    )
    values = _plane_values(PLANE_A, PLANE_B, PAIR.d, PAIR.eps_r)
    case.expected = {
        **values,
        "formula": "C = eps0 eps_r a b / d;  f_mn = c0 / (2 sqrt(eps_r)) sqrt((m/a)^2 + (n/b)^2), first (1,0)",
        "source": "parallel-plate capacitor; magnetic-wall cavity model",
        "oracle": "pi_oracles.cavity.rect_cavity_resonances",
        "oracle_status": "verified",
        "impedance_fixture": "fixtures/oracles/ac-pdn/rect-circular-ports-surface-impedance.csv",
        "parameters": {"a_mm": a, "b_mm": b, "d_um": PAIR.d / 1e-6, "eps_r": PAIR.eps_r, "tan_d": PAIR.tan_d,
                       "port_xy_mm": [[px / MM, py / MM] for px, py in PORT_XY], "port_radius_mm": PORT_RADIUS_MM},
        "notes": [
            "Fringing is neglected (magnetic-wall edges); its relative effect on C is of order d/a = 1e-3.",
            "Resonances are lossless TM_mn0 modes; f_10 is the first.",
            "Z(f) at the ports is the referenced oracle fixture (rotation does not change it); that fixture assumes thick plates, "
            "the board has 35 um copper, which matters only where the skin depth exceeds the copper.",
        ],
    }
    return case


CAP_C_F = 100e-9
CAP_ESR_OHM = 10e-3
CAP_ESL_H = 0.4e-9


def mounted_capacitor() -> AcCase:
    a, d = 50.0, 0.1
    x0, y0 = 100.0, 100.0
    cx, cy = x0 + a / 2, y0 + a / 2
    board = Board("mounted-capacitor", (x0 - 5.0, y0 - 5.0, x0 + a + 5.0, y0 + a + 5.0), core_mm=d, eps_r=4.3, tan_d=0.02)
    board.pads = [
        Pad("C1", "VDD", cx - 0.8, cy, 0.8, 0.95, number="1"),
        Pad("C1", "GND", cx + 0.8, cy, 0.8, 0.95, number="2"),
        *_ports(x0, y0, [(10.0, 10.0)]),
    ]
    via_x = cx + 0.8 + 1.0
    board.segments = [Segment((cx + 0.8, cy), (via_x, cy), 0.5, "GND")]
    board.vias = [Via(via_x, cy, 0.6, 0.3, "GND")]
    board.zones = _planes(x0, y0, a, a)
    part_f0 = 1 / (2 * math.pi * math.sqrt(CAP_ESL_H * CAP_C_F))
    case = AcCase(
        "mounted-capacitor",
        "50 x 50 mm plane pair (100 um, eps_r 4.3) with a 0603 capacitor at the centre: pad 1 on the top plane, pad 2 "
        "through a 1 mm, 0.5 mm wide track to a 0.3 mm via into the bottom plane; one port 10 mm from a corner",
        board,
    )
    plane = _plane_values(a * MM, a * MM, d * MM, 4.3)
    case.expected = {
        "part": {"c_f": CAP_C_F, "esr_ohm": CAP_ESR_OHM, "esl_h": CAP_ESL_H, "series_resonance_hz": part_f0,
                 "z_at_resonance_ohm": abs(complex(series_rlc_impedance(part_f0, CAP_ESR_OHM, CAP_ESL_H, CAP_C_F)))},
        "plane": plane,
        "mounted_series_resonance_hz": None,
        "formula": "Z = ESR + j w (ESL + L_mount) + 1 / (j w C);  f0 = 1 / (2 pi sqrt((ESL + L_mount) C))",
        "source": "series R-L-C (pi_oracles.circuits); plane values as in plane-pair",
        "oracle": "pi_oracles.circuits.series_rlc_impedance",
        "oracle_status": "part verified; the mounting inductance has no closed form",
        "parameters": {"a_mm": a, "d_um": d * 1e3, "eps_r": 4.3, "via_drill_mm": 0.3, "via_size_mm": 0.6,
                       "track_mm": {"length": 1.0, "width": 0.5}, "port_xy_mm": [10.0, 10.0]},
        "notes": [
            "The part values are stated inputs for the setup, not a datasheet model.",
            "L_mount (pads, track, via and the plane spreading to the port) has no closed form here, so "
            "mounted_series_resonance_hz is left null.",
            "The bottom-plane pad of the port and the via are the only breaks in the planes besides the capacitor's "
            "clearance cut-outs in the top plane.",
        ],
    }
    return case


def usb_pd_trigger() -> AcCase:
    """A two-layer, 1.6 mm board shaped like a USB-PD trigger: VBUS pour on
    top from the input end to the load end through a neck, GND pour below,
    GND vias through the VBUS pour at both ends (as under a regulator's and a
    load's ground pads), and a pad-pair port at each end."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 20.0
    board = Board("usb-pd-trigger", (x0, y0, x0 + a, y0 + b), eps_r=4.5, tan_d=0.02)
    vbus = (
        (x0 + 1.0, y0 + 2.0), (x0 + 11.0, y0 + 2.0), (x0 + 11.0, y0 + 7.0), (x0 + 25.0, y0 + 7.0),
        (x0 + 25.0, y0 + 3.0), (x0 + 39.0, y0 + 3.0), (x0 + 39.0, y0 + 17.0), (x0 + 25.0, y0 + 17.0),
        (x0 + 25.0, y0 + 13.0), (x0 + 11.0, y0 + 13.0), (x0 + 11.0, y0 + 18.0), (x0 + 1.0, y0 + 18.0),
    )
    gnd = ((x0 + 0.5, y0 + 0.5), (x0 + a - 0.5, y0 + 0.5), (x0 + a - 0.5, y0 + b - 0.5), (x0 + 0.5, y0 + b - 0.5))
    board.zones = [Zone("VBUS", vbus, "F.Cu", ZONE_MIN_THICKNESS, clearance=0.3), Zone("GND", gnd, "B.Cu", ZONE_MIN_THICKNESS, clearance=0.3)]
    ports = [(4.0, 10.0), (35.0, 10.0)]
    board.pads = []
    for k, (px, py) in enumerate(ports, start=1):
        d = 1.0
        board.pads.append(Pad(f"P{k}", "VBUS", x0 + px, y0 + py, d, d, shape="circle"))
        board.pads.append(Pad(f"P{k}R", "GND", x0 + px, y0 + py, d, d, shape="circle", layer="B.Cu"))
    # 1.5 mm pitch: antipads (0.6 mm via + 0.3 mm clearance) leave 0.3 mm
    # copper webs between them, as under a QFN ground pad.
    vias = [(6.0 + 1.5 * i, 6.0 + 1.5 * j) for i in range(3) for j in range(2)]
    vias += [(30.0 + 1.5 * i, 5.5 + 1.5 * j) for i in range(4) for j in range(3)]
    board.vias = [Via(x0 + vx, y0 + vy, 0.6, 0.3, "GND") for vx, vy in vias]
    case = AcCase(
        "usb-pd-trigger",
        "40 x 20 mm two-layer 1.6 mm board (eps_r 4.5, tan d 0.02) shaped like a USB-PD trigger: VBUS pour on F.Cu "
        "from the input end to the load end through a 6 mm neck, GND pour on B.Cu, 18 GND vias (0.3 mm drill) through "
        "the VBUS pour with 0.3 mm clearance near both ends, and a 1 mm pad-pair port at each end",
        board,
        tolerance_basis="no closed form: the board is geometry for engine tests",
    )
    case.expected = {
        "oracle": None,
        "oracle_status": "no closed form",
        "parameters": {"board_mm": [a, b], "core_mm": board.core_mm, "eps_r": 4.5, "tan_d": 0.02,
                       "port_xy_mm": [list(p) for p in ports], "port_pad_mm": 1.0, "gnd_vias": len(vias),
                       "via_drill_mm": 0.3, "via_size_mm": 0.6, "via_pitch_mm": 1.5, "zone_clearance_mm": 0.3},
        "notes": [
            "Representative, not analytic: a power pour from an input to a load over a ground pour, with the "
            "antipads ground vias make in the power pour.",
        ],
    }
    return case


def cavity_coupling() -> AcCase:
    """Two cavities coupled through one antipad: a four-layer
    board with a VA plane on F.Cu, a GND plane on In1.Cu with one round
    opening, In2.Cu empty and a VB plane on B.Cu. Port 1 is across the upper
    cavity (F.Cu to In1.Cu), port 2 across the lower one (In1.Cu to B.Cu), on
    either side of the opening; each is a post of the marker pad's radius."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    dielectrics = (Dielectric(0.2, "prepreg"), Dielectric(0.8, "core"), Dielectric(0.2, "prepreg"))
    board = Board("cavity-coupling", (x0, y0, x0 + a, y0 + b), copper=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"),
                  dielectrics=dielectrics)
    plane = ((x0 + 1.0, y0 + 1.0), (x0 + a - 1.0, y0 + 1.0), (x0 + a - 1.0, y0 + b - 1.0), (x0 + 1.0, y0 + b - 1.0))
    board.zones = [Zone("VA", plane, "F.Cu", ZONE_MIN_THICKNESS), Zone("GND", plane, "In1.Cu", ZONE_MIN_THICKNESS),
                   Zone("VB", plane, "B.Cu", ZONE_MIN_THICKNESS)]
    centre, r, n = (x0 + 20.0, y0 + 15.0), 2.0, 64
    opening = tuple((centre[0] + r * math.cos(2 * math.pi * k / n), centre[1] + r * math.sin(2 * math.pi * k / n))
                    for k in range(n))
    board.keepouts = [Keepout(opening, "In1.Cu")]
    ports = [(10.0, 15.0, "F.Cu", "In1.Cu"), (30.0, 15.0, "In1.Cu", "B.Cu")]
    d = 1.0
    board.pads = [Pad("P1", "VA", x0 + 10.0, y0 + 15.0, d, d, shape="circle"),
                  Pad("P2", "VB", x0 + 30.0, y0 + 15.0, d, d, shape="circle", layer="B.Cu")]
    case = AcCase(
        "cavity-coupling",
        "40 x 30 mm four-layer board (eps_r 4.5, tan d 0.02; 0.2 mm prepreg, 0.8 mm core, 0.2 mm prepreg): VA plane "
        "on F.Cu, GND plane on In1.Cu with one 4 mm round opening in the middle, In2.Cu empty, VB plane on B.Cu; "
        "port 1 across F.Cu-In1.Cu and port 2 across In1.Cu-B.Cu, 10 mm either side of the opening",
        board,
        tolerance_basis="no closed form: the board is geometry for engine tests",
    )
    case.expected = {
        "oracle": None,
        "oracle_status": "no closed form",
        "ports": [{"xy_mm": [x0 + px, y0 + py], "radius_mm": d / 2, "upper": up, "lower": lo} for px, py, up, lo in ports],
        "parameters": {"board_mm": [a, b], "plane_margin_mm": 1.0, "opening_centre_mm": list(centre),
                       "opening_radius_mm": r, "opening_segments": n,
                       "dielectrics_mm": [x.thickness for x in dielectrics], "eps_r": 4.5, "tan_d": 0.02},
        "notes": [
            "The marker pads only show where the ports are: port 1 is a post of the pad radius from F.Cu to In1.Cu, "
            "port 2 one from In1.Cu to B.Cu; KiCad holds no pad on an inner layer.",
            "The opening is a keepout of 64 segments, so both solvers see the same polygon through KiCad's fill.",
        ],
    }
    return case


AC_CASES = (plane_pair, mounted_capacitor, usb_pd_trigger, cavity_coupling)
