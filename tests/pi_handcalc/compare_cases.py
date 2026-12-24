"""Boards for comparing the AC engines on board-level geometry (fixtures only).

The hand-calculation AC cases place their ports as pad pairs on two layers,
which a board-level tool cannot take as ports. These cases keep the same
planes and put each port on a part instead: ``Un`` has a rail pad and a
ground pad 1 mm apart, each with a through via in the pad, as an IC's power
pins or a capacitor would be mounted. Every engine then sees the same
copper, and every port is a component with a rail pin and
a reference pin.
"""

from __future__ import annotations

import math

from .ac_cases import ZONE_MIN_THICKNESS, AcCase
from .kicad import Board, Dielectric, Keepout, Pad, Segment, Via, Zone

PAD_MM = 0.8
PITCH_MM = 1.0
VIA_SIZE_MM = 0.6
VIA_DRILL_MM = 0.3
CLEARANCE_MM = 0.2
BASIS = "no closed form: regression golden (fixtures/golden/ac-cell)"


def _part(ref, rail, x, y, layer="F.Cu", reference="GND"):
    """A two-pin port part at ``(x, y)``: pin 1 on ``rail`` and pin 2 on
    ``reference``, ``PITCH_MM`` apart along x, a via in each pad."""
    xs = (x - PITCH_MM / 2, x + PITCH_MM / 2)
    pads = [Pad(ref, net, px, y, PAD_MM, PAD_MM, layer=layer, number=str(k))
            for k, (px, net) in enumerate(zip(xs, (rail, reference)), start=1)]
    vias = [Via(px, y, VIA_SIZE_MM, VIA_DRILL_MM, net) for px, net in zip(xs, (rail, reference))]
    return pads, vias


def _grid_parts(refs, rail, x, y, layer="F.Cu", reference="GND"):
    """Two two-pin parts stacked 1 mm apart with their pins crossed, so the
    four vias form a 2 x 2 rail/ground checkerboard at 1 mm, as under a
    BGA's power pins (closely coupled vias)."""
    upper = _part(refs[0], rail, x, y - 0.5, layer, reference)
    lower = _part(refs[1], reference, x, y + 0.5, layer, rail)
    return [upper, lower]


def _rect(x0, y0, a, b, margin=0.0):
    return ((x0 + margin, y0 + margin), (x0 + a - margin, y0 + margin),
            (x0 + a - margin, y0 + b - margin), (x0 + margin, y0 + b - margin))


def _place(board, parts):
    for pads, vias in parts:
        board.pads += pads
        board.vias += vias


def _notes():
    return [
        "Each port is a part: pin 1 on the rail, pin 2 on GND, a 0.6 mm via (0.3 mm drill) in each 0.8 mm pad, "
        "pins 1 mm apart; the part is the port, with its rail and ground pins.",
        "Planes clear other nets by 0.2 mm, so every through via leaves an antipad in the planes it passes.",
        "The GND plane lies between each part and its rail plane, and the parts sit on an outer layer with no "
        "plane, so each rail via crosses the GND plane (the cell engine's port rule).",
    ]


def cmp_plane_pair() -> AcCase:
    x0, y0, a, b, d = 100.0, 100.0, 100.0, 80.0, 0.1
    dielectrics = (Dielectric(0.1, "prepreg", 4.3), Dielectric(d, "core", 4.3), Dielectric(0.1, "prepreg", 4.3))
    board = Board("cmp-plane-pair", (x0 - 5.0, y0 - 5.0, x0 + a + 5.0, y0 + b + 5.0),
                  copper=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"), dielectrics=dielectrics)
    rect = _rect(x0, y0, a, b)
    board.zones = [Zone("GND", rect, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", rect, "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    ports = [(22.0, 17.0), (71.0, 58.0)]
    _place(board, [_part(f"U{k}", "VDD", x0 + px, y0 + py) for k, (px, py) in enumerate(ports, start=1)])
    case = AcCase("cmp-plane-pair",
                  "plane pair with part ports: 100 x 80 mm, GND on In1.Cu and VDD on In2.Cu 100 um apart (eps_r 4.3, "
                  "tan d 0.02; 0.1 mm prepreg to the outer layers, which hold only the parts), two-pin ports U1 and "
                  "U2 on F.Cu at the oracle's positions", board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"a_mm": a, "b_mm": b, "d_mm": d, "ports_mm": ports}, "notes": _notes()}
    return case


def cmp_cavity_coupling() -> AcCase:
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    dielectrics = (Dielectric(0.2, "prepreg"), Dielectric(0.8, "core"), Dielectric(0.2, "prepreg"))
    board = Board("cmp-cavity-coupling", (x0, y0, x0 + a, y0 + b), copper=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"),
                  dielectrics=dielectrics)
    plane = _rect(x0, y0, a, b, 1.0)
    board.zones = [Zone(net, plane, layer, ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)
                   for net, layer in (("VA", "F.Cu"), ("GND", "In1.Cu"), ("VB", "B.Cu"))]
    centre, r, n = (x0 + 20.0, y0 + 15.0), 2.0, 64
    board.keepouts = [Keepout(tuple((centre[0] + r * math.cos(2 * math.pi * k / n),
                                     centre[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)), "In1.Cu")]
    _place(board, [_part("U1", "VA", x0 + 10.0, y0 + 15.0, layer="B.Cu"), _part("U2", "VB", x0 + 30.0, y0 + 15.0)])
    case = AcCase("cmp-cavity-coupling",
                  "cavity-coupling with part ports: VA on F.Cu, GND on In1.Cu with a 4 mm opening, VB on B.Cu; U1 "
                  "(VA/GND) on B.Cu and U2 (VB/GND) on F.Cu, 10 mm either side of the opening, each part's rail via "
                  "crossing the GND plane to its rail plane on the far side", board,
                  tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "opening_radius_mm": r,
                                                    "dielectrics_mm": [x.thickness for x in dielectrics]},
                     "notes": _notes()}
    return case


def cmp_usb_pd() -> AcCase:
    x0, y0, a, b = 100.0, 100.0, 40.0, 20.0
    dielectrics = (Dielectric(0.1, "prepreg"), Dielectric(1.4, "core"), Dielectric(0.1, "prepreg"))
    board = Board("cmp-usb-pd", (x0, y0, x0 + a, y0 + b), copper=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"),
                  dielectrics=dielectrics)
    vbus = (
        (x0 + 1.0, y0 + 2.0), (x0 + 11.0, y0 + 2.0), (x0 + 11.0, y0 + 7.0), (x0 + 25.0, y0 + 7.0),
        (x0 + 25.0, y0 + 3.0), (x0 + 39.0, y0 + 3.0), (x0 + 39.0, y0 + 17.0), (x0 + 25.0, y0 + 17.0),
        (x0 + 25.0, y0 + 13.0), (x0 + 11.0, y0 + 13.0), (x0 + 11.0, y0 + 18.0), (x0 + 1.0, y0 + 18.0),
    )
    board.zones = [Zone("GND", _rect(x0, y0, a, b, 0.5), "In1.Cu", ZONE_MIN_THICKNESS, clearance=0.3),
                   Zone("VBUS", vbus, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.3)]
    vias = [(6.0 + 1.5 * i, 6.0 + 1.5 * j) for i in range(3) for j in range(2)]
    vias += [(30.0 + 1.5 * i, 5.5 + 1.5 * j) for i in range(4) for j in range(3)]
    board.vias = [Via(x0 + vx, y0 + vy, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for vx, vy in vias]
    _place(board, [_part("U1", "VBUS", x0 + 4.0, y0 + 10.0), _part("U2", "VBUS", x0 + 35.0, y0 + 13.0)])
    case = AcCase("cmp-usb-pd",
                  "usb-pd-trigger with part ports: 40 x 20 mm four-layer (0.1 / 1.4 / 0.1 mm, eps_r 4.5), GND pour on "
                  "In1.Cu over a VBUS pour on In2.Cu that runs through a neck, 18 GND vias through the VBUS pour; U1 at the input end, U2 at the load end", board,
                  tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "gnd_vias": len(vias)}, "notes": _notes()}
    return case


def cmp_stitched_stack() -> AcCase:
    """Four layers: parts on F.Cu, GND on In1.Cu, VDD on In2.Cu, GND on
    B.Cu, the GND planes stitched at 5 mm round the edge. Exercises the
    via models (rail and ground vias 1 mm apart under each part, groups of
    coupled vias), two GND planes around one rail, and coarsening."""
    x0, y0, a, b = 100.0, 100.0, 40.0, 30.0
    dielectrics = (Dielectric(0.1, "prepreg"), Dielectric(1.2, "core"), Dielectric(0.1, "prepreg"))
    board = Board("cmp-stitched-stack", (x0, y0, x0 + a, y0 + b), copper=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"),
                  dielectrics=dielectrics)
    board.zones = [Zone("GND", _rect(x0, y0, a, b, 0.5), "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", _rect(x0, y0, a, b, 2.0), "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("GND", _rect(x0, y0, a, b, 0.5), "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    edge = [(1.0 + 5.0 * i, y) for i in range(8) for y in (1.0, b - 1.0)]
    edge += [(x, 1.0 + 5.0 * j) for j in range(1, 6) for x in (1.0, a - 1.0)]
    board.vias = [Via(x0 + vx, y0 + vy, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for vx, vy in edge]
    _place(board, [*_grid_parts(("U1", "U4"), "VDD", x0 + 10.0, y0 + 15.0), _part("U2", "VDD", x0 + 32.0, y0 + 10.0),
                   _part("U3", "VDD", x0 + 32.0, y0 + 20.0)])
    case = AcCase("cmp-stitched-stack",
                  "40 x 30 mm four-layer (0.1 / 1.2 / 0.1 mm, eps_r 4.5, tan d 0.02): parts on F.Cu, GND on In1.Cu "
                  "and B.Cu stitched at 5 mm round the edge, VDD on In2.Cu (2 mm margin); U1 and U4 two-pin parts "
                  "with crossed pins (a 2 x 2 rail/ground via checkerboard at 1 mm), U2 and U3 two-pin ports", board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "dielectrics_mm": [x.thickness for x in dielectrics],
                                                    "stitching_vias": len(edge)},
                     "notes": _notes()}
    return case





def _circle(cx, cy, r, n=48):
    return tuple((cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n))


def _rounded(x0, y0, x1, y1, r, n=8):
    """A rectangle with corners rounded to radius ``r`` (``n`` segments a corner)."""
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        pts += [(cx + r * math.cos(math.radians(a0 + 90 * k / n)), cy + r * math.sin(math.radians(a0 + 90 * k / n)))
                for k in range(n + 1)]
    return tuple(pts)


def _layers(n):
    return ("F.Cu", *(f"In{k}.Cu" for k in range(1, n - 1)), "B.Cu")


def _bga(ref, rail, x, y, n=10, pitch=1.0, reference="GND", pad=0.5, via=(0.5, 0.25)):
    """An n x n ball field at ``pitch``, rail and reference in a
    checkerboard, a via in every pad (one part, one port)."""
    pads, vias = [], []
    for i in range(n):
        for j in range(n):
            net = rail if (i + j) % 2 == 0 else reference
            px, py = x + (i - (n - 1) / 2) * pitch, y + (j - (n - 1) / 2) * pitch
            pads.append(Pad(ref, net, px, py, pad, pad, shape="circle", number=str(i * n + j + 1)))
            vias.append(Via(px, py, via[0], via[1], net))
    return pads, vias


def _edge_stitch(x0, y0, a, b, pitch, inset=1.0, net="GND"):
    nx, ny = int((a - 2 * inset) // pitch), int((b - 2 * inset) // pitch)
    pts = {(x0 + inset + pitch * i, y) for i in range(nx + 1) for y in (y0 + inset, y0 + b - inset)}
    pts |= {(x, y0 + inset + pitch * j) for j in range(ny + 1) for x in (x0 + inset, x0 + a - inset)}
    return [Via(px, py, VIA_SIZE_MM, VIA_DRILL_MM, net) for px, py in sorted(pts)]


def cmp_bga_field() -> AcCase:
    """Six layers, a 10 x 10 BGA power/ground field at 1 mm over a GND/VDD
    pair, a second VDD plane tied through the field, decoupling sites on the
    bottom. The antipads of the field leave thin webs in every plane."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    eps, tand = 4.0, 0.015
    dielectrics = tuple(Dielectric(t, k, eps, tand) for t, k in ((0.1, "prepreg"), (0.1, "core"), (0.8, "prepreg"),
                                                                  (0.1, "core"), (0.1, "prepreg")))
    board = Board("cmp-bga-field", (x0, y0, x0 + a, y0 + b), copper=_layers(6), dielectrics=dielectrics)
    outer, inner = _rect(x0, y0, a, b, 0.5), _rect(x0, y0, a, b, 1.5)
    board.zones = [Zone("GND", outer, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", inner, "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", inner, "In3.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("GND", outer, "In4.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    bx, by = x0 + 16.0, y0 + 20.0
    parts = [_bga("U1", "VDD", bx, by), _part("U2", "VDD", x0 + 44.0, y0 + 8.0)]
    # C1 and C2 sit on the BGA's own vias (rail pin on a VDD ball's via,
    # ground pin on a GND ball's), as decoupling under a BGA does
    caps = [("C1", bx, by - 0.5), ("C2", bx + 3.0, by - 3.5), ("C3", bx + 9.0, by + 6.0), ("C4", x0 + 40.0, y0 + 32.0)]
    parts += [_part(r, "VDD", cx, cy, layer="B.Cu") for r, cx, cy in caps]
    _place(board, parts)
    seen, unique = set(), []
    for v in board.vias:
        if (round(v.x, 6), round(v.y, 6)) not in seen:
            seen.add((round(v.x, 6), round(v.y, 6)))
            unique.append(v)
    board.vias = unique + _edge_stitch(x0, y0, a, b, 4.0)
    case = AcCase("cmp-bga-field",
                  "50 x 40 mm six-layer (0.1 / 0.1 / 0.8 / 0.1 / 0.1 mm, eps_r 4.0, tan d 0.015): parts on F.Cu and "
                  "B.Cu, GND on In1.Cu and In4.Cu, VDD on In2.Cu and In3.Cu; U1 a 10 x 10 BGA field at 1 mm (50 VDD "
                  "and 50 GND balls in a checkerboard, a via in every ball), U2 a two-pin port far away, C1-C4 two-pin "
                  "decoupling sites on B.Cu under and around U1; GND stitched at 4 mm round the edge", board,
                  tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "bga": {"n": 10, "pitch_mm": 1.0, "ball_mm": 0.5,
                                                                                "via_mm": [0.5, 0.25]}},
                     "notes": [*_notes(), "U1 is one port: its 50 VDD balls against its 50 GND balls."]}
    return case


def cmp_split_plane() -> AcCase:
    """Two rails sharing In2.Cu across a slanted, jogged split; VDD1 is an
    L with a notch and a narrow neck; GND has mounting-hole voids and a
    rotated slot; a rounded VDD2 pour on In4.Cu; GND poured on B.Cu."""
    x0, y0, a, b = 100.0, 100.0, 60.0, 45.0
    dielectrics = tuple(Dielectric(t, k) for t, k in ((0.15, "prepreg"), (0.15, "core"), (0.5, "prepreg"),
                                                      (0.15, "core"), (0.15, "prepreg")))
    board = Board("cmp-split-plane", (x0, y0, x0 + a, y0 + b), copper=_layers(6), dielectrics=dielectrics)
    P = lambda x, y: (x0 + x, y0 + y)  # noqa: E731
    # VDD1: a band along the top with a notch, a 2.5 mm neck down the left
    # edge, a block at the bottom left; VDD2 fills the rest 0.5 mm away,
    # into the notch (the split's jog)
    vdd1 = (P(1, 1), P(28, 1), P(33, 19), P(18, 19), P(18, 14), P(14, 14), P(14, 19), P(3.5, 19), P(3.5, 28),
            P(12, 28), P(12, 44), P(1, 44))
    vdd2 = (P(28.55, 0.5), P(59.5, 0.5), P(59.5, 44.5), P(12.5, 44.5), P(12.5, 27.5), P(4, 27.5), P(4, 19.5),
            P(13.5, 19.5), P(13.5, 13.5), P(18.5, 13.5), P(18.5, 19.5), P(33.55, 19.5))
    gnd = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone("GND", gnd, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD1", vdd1, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.25),
                   Zone("VDD2", vdd2, "In2.Cu", ZONE_MIN_THICKNESS, clearance=0.25),
                   Zone("GND", gnd, "In3.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD2", _rounded(x0 + 34, y0 + 4, x0 + 57, y0 + 41, 6.0), "In4.Cu", ZONE_MIN_THICKNESS,
                        clearance=CLEARANCE_MM),
                   Zone("GND", gnd, "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    slot = [(math.cos(math.radians(30)) * u - math.sin(math.radians(30)) * v,
             math.sin(math.radians(30)) * u + math.cos(math.radians(30)) * v) for u, v in ((-4, -1), (4, -1), (4, 1), (-4, 1))]
    board.keepouts = [Keepout(_circle(x0 + 4, y0 + 4, 1.6), layer) for layer in ("In1.Cu", "In2.Cu", "In3.Cu", "B.Cu")]
    board.keepouts += [Keepout(_circle(x0 + 56, y0 + 41, 1.6), layer) for layer in ("In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu")]
    board.keepouts += [Keepout(tuple((x0 + 45 + u, y0 + 30 + v) for u, v in slot), layer) for layer in ("In1.Cu", "In3.Cu")]
    _place(board, [_part("U1", "VDD1", x0 + 6.0, y0 + 10.0), _part("U2", "VDD1", x0 + 6.0, y0 + 38.0),
                   _part("U3", "VDD2", x0 + 45.0, y0 + 12.0), _part("U4", "VDD2", x0 + 30.0, y0 + 38.0)])
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    case = AcCase("cmp-split-plane",
                  "60 x 45 mm six-layer (0.15 / 0.15 / 0.5 / 0.15 / 0.15 mm, eps_r 4.5): VDD1 and VDD2 share In2.Cu "
                  "across a slanted 0.5 mm split that jogs into a notch; VDD1 a top band, a 2.5 mm neck down the "
                  "left edge and a bottom-left block; GND on In1.Cu, "
                  "In3.Cu and B.Cu with two 3.2 mm mounting-hole voids and a rotated 8 x 2 mm slot; a rounded VDD2 "
                  "pour on In4.Cu; U1, U2 on VDD1 either side of the neck, U3, U4 on VDD2", board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "rails": ["VDD1", "VDD2"]}, "notes": _notes()}
    return case


def cmp_deep_stack() -> AcCase:
    """Ten layers alternating ground and power with mixed dielectrics: VDD on
    In2.Cu and In5.Cu tied by vias, a smaller VIO plane on In7.Cu, a thin
    GND-GND core, and a 4 mm GND stitching grid through every plane."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    thick = ((0.075, "prepreg"), (0.075, "core"), (0.2, "prepreg"), (0.05, "core"), (0.2, "prepreg"),
             (0.075, "core"), (0.3, "prepreg"), (0.075, "core"), (0.075, "prepreg"))
    dielectrics = tuple(Dielectric(t, k, 3.8, 0.01) for t, k in thick)
    board = Board("cmp-deep-stack", (x0, y0, x0 + a, y0 + b), copper=_layers(10), dielectrics=dielectrics)
    gnd, vdd = _rect(x0, y0, a, b, 0.5), _rect(x0, y0, a, b, 1.5)
    vio = _rounded(x0 + 26, y0 + 4, x0 + 48, y0 + 30, 3.0)
    planes = (("GND", gnd, 1), ("VDD", vdd, 2), ("GND", gnd, 3), ("GND", gnd, 4), ("VDD", vdd, 5), ("GND", gnd, 6),
              ("VIO", vio, 7), ("GND", gnd, 8))
    board.zones = [Zone(net, poly, f"In{k}.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM) for net, poly, k in planes]
    grid = [(x0 + 3 + 4 * i, y0 + 3 + 4 * j) for i in range(12) for j in range(9)]
    keep = lambda px, py: all(abs(px - qx) > 2.5 or abs(py - qy) > 2.5  # noqa: E731
                              for qx, qy in ((x0 + 8, y0 + 20), (x0 + 42, y0 + 34), (x0 + 36, y0 + 10), (x0 + 30, y0 + 22),
                                             (x0 + 20, y0 + 8), (x0 + 12, y0 + 34)))
    board.vias = [Via(px, py, VIA_SIZE_MM, VIA_DRILL_MM, "GND") for px, py in grid if keep(px, py)]
    board.vias += [Via(x0 + 20 + dx, y0 + 8, VIA_SIZE_MM, VIA_DRILL_MM, "VDD") for dx in (-1.0, 0.0, 1.0)]
    _place(board, [*_grid_parts(("U1", "U4"), "VDD", x0 + 8.0, y0 + 20.0), _part("U2", "VDD", x0 + 42.0, y0 + 34.0),
                   _part("C1", "VDD", x0 + 12.0, y0 + 34.0, layer="B.Cu"), _part("U3", "VIO", x0 + 36.0, y0 + 10.0),
                   _part("C2", "VIO", x0 + 30.0, y0 + 22.0, layer="B.Cu")])
    case = AcCase("cmp-deep-stack",
                  "50 x 40 mm ten-layer (eps_r 3.8, tan d 0.01; 0.075 / 0.075 / 0.2 / 0.05 / 0.2 / 0.075 / 0.3 / "
                  "0.075 / 0.075 mm): GND on In1, In3, In4, In6, In8; VDD on In2 and In5 tied by vias; a rounded VIO "
                  "plane on In7; GND stitched on a 4 mm grid through every plane; VDD ports U1/U4 (crossed pins), U2 "
                  "and C1 (B.Cu); VIO ports U3 and C2 (B.Cu)", board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "dielectrics_mm": [d[0] for d in thick],
                                                    "rails": ["VDD", "VIO"]}, "notes": _notes()}
    return case



def cmp_outer_pours() -> AcCase:
    """Four layers with ground floods on both outer layers (the parts sit in
    them), VDD on In1.Cu, a second ground on In2.Cu, and a VDD island on
    B.Cu tied down by vias with no part on it: rail and reference copper
    on the outer layers, where the engine adds its distant
    reference planes."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 40.0
    dielectrics = (Dielectric(0.2, "prepreg"), Dielectric(1.0, "core"), Dielectric(0.2, "prepreg"))
    board = Board("cmp-outer-pours", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    gnd = _rect(x0, y0, a, b, 0.5)
    island = _rounded(x0 + 30, y0 + 22, x0 + 46, y0 + 36, 2.0)
    board.zones = [Zone("GND", gnd, "F.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", _rect(x0, y0, a, b, 1.5), "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("GND", gnd, "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("GND", gnd, "B.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", island, "B.Cu", ZONE_MIN_THICKNESS, clearance=0.3, priority=1)]
    board.vias = [Via(x0 + 34 + 4 * i, y0 + 26 + 3 * j, VIA_SIZE_MM, VIA_DRILL_MM, "VDD") for i in range(3) for j in range(3)]
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    _place(board, [_part("U1", "VDD", x0 + 8.0, y0 + 10.0), _part("U2", "VDD", x0 + 40.0, y0 + 10.0),
                   _part("C1", "VDD", x0 + 12.0, y0 + 30.0, layer="B.Cu")])
    case = AcCase("cmp-outer-pours",
                  "50 x 40 mm four-layer (0.2 / 1.0 / 0.2 mm, eps_r 4.5): GND floods on F.Cu and B.Cu with the parts "
                  "in them, VDD on In1.Cu, GND on In2.Cu, a 16 x 14 mm rounded VDD island on B.Cu tied to In1.Cu by "
                  "nine vias; GND stitched at 5 mm round the edge; ports U1, U2 (F.Cu) and C1 (B.Cu)", board,
                  tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "dielectrics_mm": [0.2, 1.0, 0.2]},
                     "notes": [*_notes()[:2], "Each part's rail pad sits in the GND flood of its own layer; its rail via "
                                              "runs to the VDD plane."]}
    return case


# Via-in-pad loop: the port part against the cell grid (an E check). The
# root grid has 1.5 mm cells with lines through (100, 100); each variant
# shifts the port part by a fraction of a cell.
VIP_SHIFTS = {"a": (0.0, 0.0), "b": (0.375, 0.375), "c": (0.75, 0.375), "d": (0.1875, 0.5625)}
VIP_PORT_PIN1 = (101.5, 103.0)
VIP_SHORT_PIN1 = (108.375, 103.375)


def cmp_vip(variant: str) -> AcCase:
    """A plane pair with a port part U1 and a shorting part R1, each a
    two-pin part with a via in each pad: the loop U1 -> VDD via -> In2 VDD
    -> R1 -> GND via -> In1 GND -> U1. With R1 shorted, the port reads the
    loop inductance at 1 MHz (the 17 pF plane capacitance is negligible),
    which an inductance-only field solver computes on the same copper."""
    x0, y0, a, b = 100.0, 100.0, 12.0, 7.5
    dx, dy = VIP_SHIFTS[variant]
    dielectrics = (Dielectric(0.1, "prepreg", 4.3), Dielectric(0.2, "core", 4.3), Dielectric(0.1, "prepreg", 4.3))
    name = f"cmp-vip-{variant}"
    # a 4.5 mm margin makes the outline 21 x 16.5 mm: 14 x 11 root cells of
    # 1.5 mm (the root grid spans the outline) with lines through (100, 100)
    board = Board(name, (x0 - 4.5, y0 - 4.5, x0 + a + 4.5, y0 + b + 4.5), copper=_layers(4), dielectrics=dielectrics)
    rect = _rect(x0, y0, a, b)
    board.zones = [Zone("GND", rect, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VDD", rect, "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    px, py = VIP_PORT_PIN1[0] + dx, VIP_PORT_PIN1[1] + dy
    sx, sy = VIP_SHORT_PIN1
    _place(board, [_part("U1", "VDD", px + PITCH_MM / 2, py), _part("R1", "VDD", sx + PITCH_MM / 2, sy)])
    case = AcCase(name,
                  f"12 x 7.5 mm plane pair (GND In1.Cu, VDD In2.Cu, 0.2 mm core; 0.1 mm prepregs, eps_r 4.3): port "
                  f"part U1 with its pin 1 at ({px:g}, {py:g}) mm and a shorting part R1 at ({sx:g}, {sy:g}) mm, "
                  f"vias in pads; variant {variant} shifts U1 by ({dx:g}, {dy:g}) mm against the 1.5 mm root grid",
                  board, tolerance_basis="compared with FastHenry on the same copper (loop inductance at 1 MHz)")
    case.expected = {"oracle": "fasthenry", "parameters": {"plates_mm": [a, b], "port_pin1_mm": [px, py],
                                                          "short_pin1_mm": [sx, sy], "shift_mm": [dx, dy],
                                                          "short": "R1"},
                     "notes": [*_notes()[:2], "R1 is a zero-ohm short in the run, so the port sees the loop."]}
    return case


def _vip(variant):
    def make():
        return cmp_vip(variant)
    make.__name__ = f"cmp_vip_{variant}"
    return make


# Deep-stack U4 loop: the crossed U1/U4 via cluster (a 2 x 2 rail/ground
# checkerboard at 1 mm, vias in pads) on deep-stack's ten-layer stack, against
# the same 1.5 mm root grid as the via-in-pad check (variant e: a further
# offset, (0.924, 0.741) from the root lines). Variant f is deep-stack's own
# grid: roots of 50/33 x 40/27 mm with the cluster where deep-stack has it,
# (0.4242, 0.7407) mm past a root line, and U1 a port too.
U4_SHIFTS = {**VIP_SHIFTS, "e": (0.424, 0.741), "f": (0.0, 0.0)}
DEEP_ROOT = (50.0 / 33, 40.0 / 27)
U4_CLUSTER = (102.0, 103.0)
DEEP_THICK = ((0.075, "prepreg"), (0.075, "core"), (0.2, "prepreg"), (0.05, "core"), (0.2, "prepreg"),
              (0.075, "core"), (0.3, "prepreg"), (0.075, "core"), (0.075, "prepreg"))


def cmp_u4(variant: str) -> AcCase:
    """Deep-stack's planes (GND on In1, In3, In4, In6, In8; VDD on In2 and
    In5) as 12 x 7.5 mm plates with the crossed U1/U4 parts and a shorting
    part R1: with R1 shorted, port U4 reads the loop through the cluster's
    vias and the planes at 1 MHz, which an inductance-only field solver
    computes on the same copper."""
    x0, y0, a, b = 100.0, 100.0, 12.0, 7.5
    dx, dy = U4_SHIFTS[variant]
    dielectrics = tuple(Dielectric(t, k, 3.8, 0.01) for t, k in DEEP_THICK)
    name = f"cmp-u4-{variant}"
    outline = (x0 - 4.5, y0 - 4.5, x0 + a + 4.5, y0 + b + 4.5)
    cx, cy = U4_CLUSTER[0] + dx, U4_CLUSTER[1] + dy
    if variant == "f":
        # 14 x 11 roots of deep-stack's size, the cluster centre as far past
        # a root line as deep-stack's (108, 120) is: 0.4242 and 0.7407 mm
        rx, ry = DEEP_ROOT
        outline = (x0 - 4.5, y0 - 4.5, x0 - 4.5 + 14 * rx, y0 - 4.5 + 11 * ry)
        cx, cy = x0 - 4.5 + 4 * rx + (108.0 - 100.0 - 5 * rx), y0 - 4.5 + 5 * ry + (120.0 - 100.0 - 13 * ry)
    board = Board(name, outline, copper=_layers(10), dielectrics=dielectrics)
    rect = _rect(x0, y0, a, b)
    planes = (("GND", 1), ("VDD", 2), ("GND", 3), ("GND", 4), ("VDD", 5), ("GND", 6), ("GND", 8))
    board.zones = [Zone(net, rect, f"In{k}.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM) for net, k in planes]
    sx, sy = VIP_SHORT_PIN1
    _place(board, [*_grid_parts(("U1", "U4"), "VDD", cx, cy), _part("R1", "VDD", sx + PITCH_MM / 2, sy)])
    case = AcCase(name,
                  f"12 x 7.5 mm plates on deep-stack's ten-layer stack (GND In1/3/4/6/8, VDD In2/5): the crossed "
                  f"U1/U4 parts centred at ({cx:g}, {cy:g}) mm, port U4, and a shorting part R1 at ({sx:g}, {sy:g}) "
                  f"mm, vias in pads; variant {variant} "
                  + ("is deep-stack's root grid with the cluster where deep-stack has it (ports U1 and U4)"
                     if variant == "f" else f"shifts the cluster by ({dx:g}, {dy:g}) mm against the 1.5 mm root grid"),
                  board, tolerance_basis="compared with FastHenry on the same copper (loop inductance at 1 MHz)")
    case.expected = {"oracle": "fasthenry", "parameters": {"plates_mm": [a, b], "cluster_mm": [cx, cy],
                                                          "short_pin1_mm": [sx, sy], "shift_mm": [dx, dy],
                                                          "short": "R1", "port": "U4"},
                     "notes": [*_notes()[:2], "R1 is a zero-ohm short in the run, so the port sees the loop."]}
    return case


def _u4(variant):
    def make():
        return cmp_u4(variant)
    make.__name__ = f"cmp_u4_{variant}"
    return make


def cmp_loop_2l() -> AcCase:
    """Two coplanar F.Cu strips (VDD and GND, 2 mm wide, 0.5 mm apart, 28 mm
    between the port and the short) on a two-layer board with nothing on
    B.Cu: the loop's field lies outside the stack, so its inductance tests
    how the engine closes outer copper's field (open space, FastHenry)."""
    width, gap, x0, x1, yc = 2.0, 0.5, 100.6, 129.4, 115.0
    name = "cmp-loop-2l"
    yv, yg = yc - (gap + width) / 2, yc + (gap + width) / 2
    board = Board(name, (95.0, 105.0, 135.0, 125.0))
    board.segments = [Segment((x0 + width / 2, yv), (x1 - width / 2, yv), width, "VDD"),
                      Segment((x0 + width / 2, yg), (x1 - width / 2, yg), width, "GND")]
    for ref, x in (("U1", 101.0), ("R1", 129.0)):
        board.pads += [Pad(ref, "VDD", x, yv, PAD_MM, PAD_MM, number="1"),
                       Pad(ref, "GND", x, yg, PAD_MM, PAD_MM, number="2")]
    case = AcCase(name, f"coplanar strip loop on F.Cu, {width:g} mm strips {gap:g} mm apart, port U1 at x = 101, "
                        "short R1 at x = 129, nothing on B.Cu", board,
                  tolerance_basis="compared with FastHenry in open space (loop inductance at 1 MHz)")
    case.expected = {"oracle": "fasthenry", "parameters": {"strip_mm": width, "gap_mm": gap, "short": "R1",
                                                          "port": "U1"},
                     "notes": ["R1 is a zero-ohm short in the run, so the port sees the loop.",
                               "FastHenry: 14.49 nH at 1 MHz (two 35 um strips, open space, converged)."]}
    return case


def cmp_rail_link() -> AcCase:
    """A regulator's rail and the load's rail beside each other on In2.Cu,
    joined by a shunt across the split."""
    x0, y0, a, b = 100.0, 100.0, 50.0, 30.0
    dielectrics = tuple(Dielectric(t, k) for t, k in ((0.1, "prepreg"), (0.1, "core"), (0.8, "prepreg")))
    board = Board("cmp-rail-link", (x0, y0, x0 + a, y0 + b), copper=_layers(4), dielectrics=dielectrics)
    gnd = _rect(x0, y0, a, b, 0.5)
    board.zones = [Zone("GND", gnd, "In1.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VIN", _rect(x0 + 1.0, y0 + 1.0, 18.9, 28.0), "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM),
                   Zone("VOUT", _rect(x0 + 20.1, y0 + 1.0, 28.9, 28.0), "In2.Cu", ZONE_MIN_THICKNESS, clearance=CLEARANCE_MM)]
    # R1 is a two-pin part whose "reference" pin is on the other rail
    _place(board, [_part("U1", "VIN", x0 + 5.0, y0 + 15.0), _part("C1", "VIN", x0 + 10.0, y0 + 8.0),
                   _part("R1", "VIN", x0 + 20.0, y0 + 15.0, reference="VOUT"),
                   _part("C2", "VOUT", x0 + 28.0, y0 + 8.0), _part("C3", "VOUT", x0 + 38.0, y0 + 20.0),
                   _part("U2", "VOUT", x0 + 42.0, y0 + 15.0)])
    board.vias += _edge_stitch(x0, y0, a, b, 5.0)
    case = AcCase("cmp-rail-link",
                  "50 x 30 mm four-layer (0.1 / 0.1 / 0.8 mm, eps_r 4.5): VIN and VOUT side by side on In2.Cu, 0.2 mm "
                  "apart, under GND on In1.Cu; U1 and C1 on VIN, C2, C3 and U2 on VOUT, R1 from VIN to VOUT across the "
                  "split", board, tolerance_basis=BASIS)
    case.expected = {"oracle": None, "parameters": {"board_mm": [a, b], "rails": ["VIN", "VOUT"]},
                     "notes": [*_notes(), "R1 has no pin on GND: it joins the two rails."]}
    return case


def _named(make):
    def made():
        case = make()
        case.maker = f"pi_handcalc.compare_cases.{make.__name__}"
        return case
    made.__name__ = make.__name__
    return made


COMPARE_CASES = tuple(_named(m) for m in (cmp_plane_pair, cmp_cavity_coupling, cmp_usb_pd, cmp_stitched_stack,
                                          cmp_bga_field, cmp_split_plane, cmp_deep_stack, cmp_outer_pours,
                                          cmp_loop_2l, cmp_rail_link))
VIP_CASES = tuple(_named(_vip(v)) for v in VIP_SHIFTS)
U4_CASES = tuple(_named(_u4(v)) for v in U4_SHIFTS)
