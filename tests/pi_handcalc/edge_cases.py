"""Edge-case boards for comparing the AC engines
(fixtures only): odd outlines and partial planes, sub-cell features, the
pour styles KiCad makes, disconnected copper, coplanar copper, extreme
stackups, HDI vias, awkward ports, and a serpentine rail in a ground flood.
"""

from __future__ import annotations

import math

from .ac_cases import ZONE_MIN_THICKNESS, AcCase
from .compare_cases import (BASIS, CLEARANCE_MM, PAD_MM, VIA_DRILL_MM, VIA_SIZE_MM, _circle, _edge_stitch, _layers,
                            _notes, _part, _place, _rect, _rounded)
from .kicad import Arc, Board, Dielectric, Pad, Via, Zone

MICRO = (0.25, 0.1)


def _case(name, description, board, parameters, notes=()):
    case = AcCase(name, description, board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": parameters, "notes": [*_notes()[:2], *notes]}
    return case


def _rotated_part(ref, rail, x, y, angle, layer="F.Cu", reference="GND"):
    """A two-pin part turned by ``angle`` degrees about its centre."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    pts = [(x - 0.5 * c, y - 0.5 * s), (x + 0.5 * c, y + 0.5 * s)]
    pads = [Pad(ref, net, px, py, PAD_MM, PAD_MM, layer=layer, number=str(k), angle=angle)
            for k, ((px, py), net) in enumerate(zip(pts, (rail, reference)), start=1)]
    return pads, [Via(px, py, VIA_SIZE_MM, VIA_DRILL_MM, net) for (px, py), net in zip(pts, (rail, reference))]


def _arc_points(cx, cy, r, a0, a1, n=12):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n)))
            for k in range(n + 1)]


def cmp_odd_outline() -> AcCase:
    """Groups 1 and 8: an L-shaped board with a curved corner, a round and a
    slanted cutout; GND stops short of the L's arm, so VDD runs on past its
    reference; ports at the corner, turned 37 degrees, spread 20 mm, and
    with two vias per pin."""
    x0, y0 = 100.0, 100.0
    dielectrics = (Dielectric(0.15, "prepreg"), Dielectric(1.2, "core"), Dielectric(0.15, "prepreg"))
    edge = ((x0, y0), *_arc_points(x0 + 52, y0 + 8, 8, -90, 0), (x0 + 60, y0 + 25), (x0 + 35, y0 + 25),
            (x0 + 35, y0 + 50), (x0 + 3, y0 + 50), (x0, y0 + 47))
    board = Board("cmp-odd-outline", (x0, y0, x0 + 60, y0 + 50), copper=_layers(4), dielectrics=dielectrics, edge=edge)
    slot = ((x0 + 17, y0 + 36), (x0 + 27, y0 + 40), (x0 + 26.2, y0 + 42), (x0 + 16.2, y0 + 38))
    board.cutouts = [("circle", x0 + 15, y0 + 12, 3.0), slot]
    gnd = ((x0, y0), (x0 + 45, y0), (x0 + 45, y0 + 25), (x0 + 35, y0 + 25), (x0 + 35, y0 + 50), (x0, y0 + 50))
    board.zones = [Zone("GND", gnd, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", edge, "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    spread = ([Pad("U3", net, x0 + px, y0 + 30, PAD_MM, PAD_MM, number=str(k))
               for k, (px, net) in enumerate(((6, "VDD"), (7, "GND"), (26, "VDD"), (27, "GND")), start=1)],
              [Via(x0 + px, y0 + 30, VIA_SIZE_MM, VIA_DRILL_MM, net) for px, net in ((6, "VDD"), (7, "GND"), (26, "VDD"), (27, "GND"))])
    double = ([Pad("U4", net, x0 + px, y0 + 8, PAD_MM, 1.8, number=str(k)) for k, (px, net) in enumerate(((39.5, "VDD"), (40.5, "GND")), start=1)],
              [Via(x0 + px, y0 + 8 + dy, 0.45, 0.2, net) for px, net in ((39.5, "VDD"), (40.5, "GND")) for dy in (-0.45, 0.45)])
    _place(board, [_part("U1", "VDD", x0 + 2.5, y0 + 47.6), _rotated_part("U2", "VDD", x0 + 26, y0 + 10, 37.0), spread, double])
    board.vias += [v for v in _edge_stitch(x0, y0, 35, 50, 5.0) if v.x < x0 + 34 or v.y < y0 + 26]
    return _case("cmp-odd-outline",
                 "L-shaped 60 x 50 mm four-layer board with a curved corner, a 6 mm round cutout and a slanted slot; "
                 "GND on In1.Cu stops at x = 45 mm so VDD on In2.Cu runs on past its reference in the L's arm; ports "
                 "U1 at the inner corner, U2 turned 37 degrees, U3 a pin group spread 20 mm, U4 with two vias per pin",
                 board, {"board_mm": [60, 50], "dielectrics_mm": [0.15, 1.2, 0.15]},
                 ["VDD in the arm (x > 45 mm) has no plane below it: only the distant references and the far planes."])


def cmp_swiss_cheese() -> AcCase:
    """Group 2: via fields whose antipads merge into slots and leave webs
    thinner than a cell, a 0.4 mm VDD neck, and vias at the board edge."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    dielectrics = (Dielectric(0.1, "prepreg"), Dielectric(0.8, "core"), Dielectric(0.1, "prepreg"))
    board = Board("cmp-swiss-cheese", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    vdd = ((x0 + 0.5, y0 + 0.5), (x0 + 24, y0 + 0.5), (x0 + 24, y0 + 14.8), (x0 + 30, y0 + 14.8), (x0 + 30, y0 + 0.5),
           (x0 + 39.5, y0 + 0.5), (x0 + 39.5, y0 + 29.5), (x0 + 30, y0 + 29.5), (x0 + 30, y0 + 15.2), (x0 + 24, y0 + 15.2),
           (x0 + 24, y0 + 29.5), (x0 + 0.5, y0 + 29.5))
    # 0.3 mm clearance round 0.45 mm vias: 1.05 mm antipads
    board.zones = [Zone("GND", _rect(x0, y0, a, b, 0.3), "In1.Cu", ZONE_MIN_THICKNESS, clearance=0.3),
                   Zone("VDD", vdd, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.3)]
    slots = [Via(x0 + 6 + 0.8 * i, y0 + 3 + 1.3 * j, 0.45, 0.2, "SIG_A") for i in range(14) for j in range(8)]
    webs = [Via(x0 + 6 + 1.15 * i, y0 + 17 + 1.15 * j, 0.45, 0.2, "SIG_B") for i in range(11) for j in range(9)]
    edge = [Via(x0 + 0.7, y0 + 3 + 1.5 * j, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for j in range(17)]
    board.vias = slots + webs + edge
    _place(board, [_part("U1", "VDD", x0 + 3, y0 + 15), _part("U2", "VDD", x0 + 20, y0 + 15),
                   _part("U3", "VDD", x0 + 35, y0 + 15)])
    return _case("cmp-swiss-cheese",
                 "40 x 30 mm four-layer board: a 14 x 8 field of signal vias at 0.8 x 1.3 mm whose antipads merge into "
                 "slots (1.05 mm antipads) with 0.25 mm webs between rows, an 11 x 9 field at 1.15 mm leaving 0.1 mm webs, VDD halves joined by a 0.4 mm "
                 "neck, GND vias 0.7 mm from the edge; ports U1, U2 either side of the fields and U3 past the neck",
                 board, {"board_mm": [a, b], "dielectrics_mm": [0.1, 0.8, 0.1]})


def cmp_kicad_pours() -> AcCase:
    """Group 3: a hatched GND plane, thermal-relief pours on the outer
    layers, a round VDD plane of many segments, and arc tracks."""
    x0, y0, a, b = 100.0, 100.0, 45.0, 35.0
    dielectrics = (Dielectric(0.1, "prepreg"), Dielectric(1.0, "core"), Dielectric(0.1, "prepreg"))
    board = Board("cmp-kicad-pours", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    full = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone("GND", full, "F.Cu", ZONE_MIN_THICKNESS, clearance=0.3, connect="thermal"),
                   Zone("GND", full, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM, hatch=(0.5, 1.0, 45.0)),
                   Zone("VDD", _circle(x0 + 22.5, y0 + 17.5, 16.0, 96), "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", full, "B.Cu", ZONE_MIN_THICKNESS, clearance=0.3, connect="thermal")]
    board.arcs = [Arc((x0 + 14.5, y0 + 9), (x0 + 18, y0 + 5.5), (x0 + 21.5, y0 + 9), 0.4, "VDD"),
                  Arc((x0 + 21.5, y0 + 9), (x0 + 25, y0 + 12.5), (x0 + 28.5, y0 + 9), 0.4, "VDD")]
    board.vias = [Via(x0 + 28.5, y0 + 9, VIA_SIZE_MM, VIA_DRILL_MM, "VDD")]
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    u1 = _part("U1", "VDD", x0 + 15, y0 + 9)
    _place(board, [u1, _part("U2", "VDD", x0 + 30, y0 + 26), _part("C1", "VDD", x0 + 12, y0 + 26, layer="B.Cu")])
    return _case("cmp-kicad-pours",
                 "45 x 35 mm four-layer board: GND on F.Cu with thermal-relief pads, GND on In1.Cu hatched (0.5 mm "
                 "lines, 1.0 mm gaps, 45 degrees), a round VDD plane on In2.Cu (96 segments), VDD on B.Cu with thermal "
                 "reliefs; a VDD arc track on F.Cu from U1's rail pad to a via; ports U1, U2 (F.Cu) and C1 (B.Cu)",
                 board, {"board_mm": [a, b], "hatch_mm": [0.5, 1.0], "dielectrics_mm": [0.1, 1.0, 0.1]})


def cmp_islands() -> AcCase:
    """Group 4: disconnected copper. A VDD island and a GND island with no
    via, and two other nets' pours left to float (run with floating)."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    dielectrics = (Dielectric(0.2, "prepreg"), Dielectric(0.8, "core"), Dielectric(0.2, "prepreg"))
    board = Board("cmp-islands", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    board.zones = [Zone("GND", _rect(x0, y0, 36, b, 0.5), "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("GND", ((x0 + 38, y0 + 4), (x0 + 48, y0 + 4), (x0 + 48, y0 + 18), (x0 + 38, y0 + 18)), "In1.Cu",
                        ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", _rect(x0, y0, 32, b, 0.5), "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", _rounded(x0 + 35, y0 + 8, x0 + 49, y0 + 36, 3.0), "In2.Cu", ZONE_MIN_THICKNESS,
                        clearance=CLEARANCE_MM),
                   Zone("VAUX", _rect(x0 + 20, y0, 30, b, 1.0), "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("AGND", ((x0 + 38, y0 + 22), (x0 + 49, y0 + 22), (x0 + 49, y0 + 39), (x0 + 38, y0 + 39)), "F.Cu",
                        ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    board.vias = _edge_stitch(x0, y0, 36, b, 5.0)
    _place(board, [_part("U1", "VDD", x0 + 8, y0 + 10), _part("U2", "VDD", x0 + 26, y0 + 30)])
    return _case("cmp-islands",
                 "50 x 40 mm four-layer board: GND on In1.Cu and VDD on In2.Cu over the left part, a rounded VDD island "
                 "on In2.Cu and a GND island on In1.Cu on the right with no via to anything, a VAUX pour on B.Cu and an "
                 "AGND pour on F.Cu (other nets, left floating); ports U1 and U2. Analyse with every net's pours",
                 board, {"board_mm": [a, b], "dielectrics_mm": [0.2, 0.8, 0.2], "floating": True},
                 ["Include the other nets (VAUX, AGND) as floating metal; the islands have no via."])


def cmp_coplanar_2l() -> AcCase:
    """Group 5: a two-layer board, VDD and GND interleaved as combs on F.Cu
    0.3 mm apart, GND on B.Cu under half of it."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    w, gap, n = 1.7, 0.3, 12
    board = Board("cmp-coplanar-2l", (x0, y0, x0 + a, y0 + b), core_mm=1.6)
    gnd = [(x0 + 0.5, y0 + 0.5), (x0 + 2.5, y0 + 0.5), (x0 + 2.5, y0 + 29.5), (x0 + 0.5, y0 + 29.5)]
    vdd = [(x0 + 37.5, y0 + 0.5), (x0 + 39.5, y0 + 0.5), (x0 + 39.5, y0 + 29.5), (x0 + 37.5, y0 + 29.5)]
    zones = [Zone("GND", tuple(gnd), "F.Cu", ZONE_MIN_THICKNESS, clearance=gap),
             Zone("VDD", tuple(vdd), "F.Cu", ZONE_MIN_THICKNESS, clearance=gap)]
    for k in range(n):
        ya = y0 + 2.0 + k * (w + gap)
        net, xa, xb = ("GND", x0 + 2.0, x0 + 37.2) if k % 2 == 0 else ("VDD", x0 + 2.8, x0 + 38.0)
        zones.append(Zone(net, ((xa, ya), (xb, ya), (xb, ya + w), (xa, ya + w)), "F.Cu", ZONE_MIN_THICKNESS, clearance=gap))
    zones.append(Zone("GND", _rect(x0, y0, 20, b, 0.5), "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM))
    board.zones = zones
    centre = lambda k: y0 + 2.0 + k * (w + gap) + w / 2  # noqa: E731
    parts = []
    for ref, x, k in (("U1", 10.0, 3), ("U2", 30.0, 7)):
        ys = (centre(k), centre(k - 1))
        parts.append(([Pad(ref, net, x0 + x, y, PAD_MM, PAD_MM, number=str(i)) for i, (y, net) in enumerate(zip(ys, ("VDD", "GND")), start=1)],
                      [Via(x0 + x, y, VIA_SIZE_MM, VIA_DRILL_MM, net) for y, net in zip(ys, ("VDD", "GND"))]))
    _place(board, parts)
    board.vias += [Via(x0 + 1.5, y0 + 3 + 5 * j, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for j in range(6)]
    return _case("cmp-coplanar-2l",
                 "40 x 30 mm two-layer board (1.6 mm core): VDD and GND interleaved on F.Cu as 1.7 mm fingers 0.3 mm "
                 "apart (12 fingers on two spines), GND on B.Cu under the left half only; ports U1 (over the B.Cu GND) "
                 "and U2 (not), each across a VDD finger and the GND finger beside it, 2 mm apart",
                 board, {"board_mm": [a, b], "finger_mm": [w, gap], "core_mm": 1.6},
                 ["The rail and reference are coplanar on F.Cu: their coupling is across the 0.3 mm gaps."])


def _offset_path(points, w):
    """The outline of a rectilinear centreline ``points`` widened to ``w``."""
    def normal(p, q):
        dx, dy = q[0] - p[0], q[1] - p[1]
        d = math.hypot(dx, dy)
        return (-dy / d, dx / d)
    left, right = [], []
    for i, p in enumerate(points):
        ns = [normal(points[i - 1], p)] if i > 0 else []
        ns += [normal(p, points[i + 1])] if i + 1 < len(points) else []
        nx, ny = sum(n[0] for n in ns), sum(n[1] for n in ns)
        h = w / 2
        left.append((p[0] + h * nx, p[1] + h * ny))
        right.append((p[0] - h * nx, p[1] - h * ny))
    return tuple(left + right[::-1])


def cmp_serpentine() -> AcCase:
    """A serpentine VDD plane in a GND flood on its own layer, between GND
    planes: same-layer coupling and the flood's added capacitance; its
    quarter wave falls in the band (a transient case later)."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    dielectrics = (Dielectric(0.1, "prepreg"), Dielectric(0.2, "core"), Dielectric(0.2, "prepreg"))
    board = Board("cmp-serpentine", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    runs, pitch, w = 7, 5.0, 2.0
    line = []
    for k in range(runs):
        y = y0 + 5.0 + k * pitch
        xs = (x0 + 5.0, x0 + 45.0) if k % 2 == 0 else (x0 + 45.0, x0 + 5.0)
        line += [(xs[0], y), (xs[1], y)]
    snake = _offset_path(line, w)
    full = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone("GND", full, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", snake, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.3, priority=1),
                   Zone("GND", full, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.3),
                   Zone("GND", full, "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    gaps = [y0 + 5.0 + pitch * (k + 0.5) for k in range(runs - 1)]
    board.vias = [Via(x0 + 9.0 + 4.0 * i, y, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for y in gaps for i in range(9)]
    board.vias += _edge_stitch(x0, y0, a, b, 4.0)
    _place(board, [_part("U1", "VDD", x0 + 6.0, y0 + 5.0), _part("U2", "VDD", x0 + 43.0, y0 + 35.0),
                   _part("U3", "VDD", x0 + 25.0, y0 + 20.0)])
    length = sum(math.dist(p, q) for p, q in zip(line, line[1:]))
    return _case("cmp-serpentine",
                 f"50 x 40 mm four-layer board: VDD on In2.Cu is a 2 mm serpentine ({runs} runs at 5 mm, {length:.0f} mm "
                 "long) in a GND flood 0.3 mm away on the same layer, GND planes on In1.Cu and B.Cu, the flood stitched "
                 "between the runs; ports U1 (start), U3 (middle) and U2 (end)",
                 board, {"board_mm": [a, b], "width_mm": w, "length_mm": length, "dielectrics_mm": [0.1, 0.2, 0.2]},
                 ["The VDD trace couples to the GND flood beside it as well as to the planes above and below."])


def cmp_extreme_stack() -> AcCase:
    """Group 6: a 25 um core next to a 1.5 mm one, 18 to 105 um copper, a
    different dielectric in every layer."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    dielectrics = (Dielectric(0.075, "prepreg", 3.4, 0.004), Dielectric(0.025, "core", 3.0, 0.003),
                   Dielectric(1.5, "core", 4.6, 0.02), Dielectric(0.1, "prepreg", 3.7, 0.01),
                   Dielectric(0.075, "prepreg", 3.4, 0.004))
    board = Board("cmp-extreme-stack", (x0, y0, x0 + a, y0 + b), copper=_layers(6), dielectrics=dielectrics,
                  copper_t={"In1.Cu": 0.105, "In2.Cu": 0.105, "In3.Cu": 0.018, "In4.Cu": 0.07})
    full = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone(net, full, layer, ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)
                   for net, layer in (("GND", "In1.Cu"), ("VDD", "In2.Cu"), ("GND", "In3.Cu"), ("VDD", "In4.Cu"))]
    board.vias = [Via(x0 + 10 + 10 * i, y0 + 20, VIA_SIZE_MM, VIA_DRILL_MM, "VDD") for i in range(4)]
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    _place(board, [_part("U1", "VDD", x0 + 8, y0 + 8), _part("U2", "VDD", x0 + 42, y0 + 32),
                   _part("C1", "VDD", x0 + 20, y0 + 30, layer="B.Cu"), _part("C2", "VDD", x0 + 40, y0 + 8, layer="B.Cu")])
    return _case("cmp-extreme-stack",
                 "50 x 40 mm six-layer board: F.Cu 35 um, 0.075 mm (3.4/0.004), In1 GND 105 um, 0.025 mm core "
                 "(3.0/0.003), In2 VDD 105 um, 1.5 mm core (4.6/0.02), In3 GND 18 um, 0.1 mm (3.7/0.01), In4 VDD 70 um, "
                 "0.075 mm (3.4/0.004), B.Cu 35 um; VDD planes tied by four vias, GND stitched at 5 mm; ports U1, U2 "
                 "(F.Cu), C1, C2 (B.Cu)",
                 board, {"board_mm": [a, b], "dielectrics_mm": [d.thickness for d in dielectrics],
                         "copper_um": [35, 105, 105, 18, 70, 35]})


def _hdi_part(ref, x, y, rail_vias, ref_vias, layer="F.Cu"):
    pads = [Pad(ref, "VDD", x - 0.5, y, PAD_MM, PAD_MM, layer=layer, number="1"),
            Pad(ref, "GND", x + 0.5, y, PAD_MM, PAD_MM, layer=layer, number="2")]
    vias = [Via(x - 0.5, y, s, d, "VDD", span, kind) for s, d, span, kind in rail_vias]
    vias += [Via(x + 0.5, y, s, d, "GND", span, kind) for s, d, span, kind in ref_vias]
    return pads, vias


def cmp_hdi() -> AcCase:
    """Group 7: microvias in the pads (stacked to reach In2), a blind via, buried
    vias tying the planes, and a back-side part on blind vias: no through
    barrel at any port."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    dielectrics = (Dielectric(0.075, "prepreg", 3.6, 0.008), Dielectric(0.1, "core", 4.0, 0.015),
                   Dielectric(0.8, "core", 4.2, 0.02), Dielectric(0.1, "core", 4.0, 0.015),
                   Dielectric(0.075, "prepreg", 3.6, 0.008))
    board = Board("cmp-hdi", (x0, y0, x0 + a, y0 + b), copper=_layers(6), dielectrics=dielectrics)
    full = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone(net, full, layer, ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)
                   for net, layer in (("GND", "In1.Cu"), ("VDD", "In2.Cu"), ("GND", "In3.Cu"), ("VDD", "In4.Cu"))]
    m = lambda top, bot: (*MICRO, (top, bot), "micro")  # noqa: E731
    blind = lambda top, bot: (0.45, 0.2, (top, bot), "blind")  # noqa: E731
    u1 = _hdi_part("U1", x0 + 8, y0 + 8, [m("F.Cu", "In1.Cu"), m("In1.Cu", "In2.Cu")], [m("F.Cu", "In1.Cu")])
    u2 = _hdi_part("U2", x0 + 32, y0 + 22, [blind("F.Cu", "In2.Cu")], [m("F.Cu", "In1.Cu")])
    c1 = _hdi_part("C1", x0 + 20, y0 + 15, [m("In4.Cu", "B.Cu")], [blind("In3.Cu", "B.Cu")], layer="B.Cu")
    _place(board, [u1, u2, c1])
    board.vias += [Via(x0 + 5 + 10 * i, y0 + 25, 0.45, 0.2, "VDD", ("In2.Cu", "In4.Cu"), "blind") for i in range(4)]
    board.vias += [Via(x0 + 5 + 10 * i, y0 + 5, 0.45, 0.2, "GND", ("In1.Cu", "In3.Cu"), "blind") for i in range(4)]
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    return _case("cmp-hdi",
                 "40 x 30 mm six-layer HDI board: GND on In1/In3, VDD on In2/In4; U1's pads on microvias (rail stacked "
                 "F-In1-In2, ground F-In1), U2's rail on a blind via F-In2, C1 (B.Cu) on a microvia B-In4 and a blind "
                 "via B-In3; buried vias tie In2-In4 and In1-In3; through vias stitch GND round the edge",
                 board, {"board_mm": [a, b], "dielectrics_mm": [d.thickness for d in dielectrics]},
                 ["No port has a through barrel: every part reaches its planes on microvias or blind vias."])


def _named(make):
    def made():
        case = make()
        case.maker = f"pi_handcalc.edge_cases.{make.__name__}"
        return case
    made.__name__ = make.__name__
    return made


EDGE_CASES = tuple(_named(m) for m in (cmp_odd_outline, cmp_swiss_cheese, cmp_kicad_pours, cmp_islands,
                                       cmp_coplanar_2l, cmp_serpentine, cmp_extreme_stack, cmp_hdi))
