"""L2: the impedance, droop and decoupling answers of one power tree agree with each other.

The board is the committed ``cmp-bga-field``: a BGA load ``U1``, a regulator
``U2`` and four capacitors on one plane pair. One setup holds the power tree;
the three analyses only ask.
"""

import copy
import json
import math
import zipfile

import pytest

from pi_handcalc.tools import ROOT, cargo_binary, run_worker, sha256_file

BOARD = ROOT / "fixtures" / "compare" / "cmp-bga-field" / "board.prism"
RAIL_V, STEP_A, RISE_S, RIPPLE_PCT, R0 = 1.0, 2.0, 20e-9, 3.0, 2e-3


def _capacitor(farad, ohm, henry):
    ac = {"kind": "rlc", "capacitance_f": farad, "esr_ohm": ohm, "esl_h": henry, "dielectric": "x5r"}
    return {"kind": "capacitor", "ac": ac}


def _terminal(name, part, pins):
    ref = {net: [f"main:{part}.{pin}" for pin in pins[part][net]] for net in ("VDD", "GND")}
    return {"id": name, "positive": ref["VDD"], "reference": ref["GND"]}


def _setup():
    with zipfile.ZipFile(BOARD) as archive:
        nets = json.loads(archive.read("design.json"))["nets"]
    pins = {}
    for net in nets:
        for t in net["terminals"]:
            pins.setdefault(t["designator"], {}).setdefault(net["name"], []).append(t["pin"])
    phase = {"percent": 100, "r0_ohm": R0, "l_out_h": 5e-9, "r_flat_ohm": 0.0, "l_skew_h": 0.0}
    fitted = {f"main:C{k}": {"source": "override", "model": _capacitor(1e-7, 0.02, 4e-10)} for k in (1, 2, 3)}
    regulator = {"source": "override", "model": {"kind": "regulator", "ac": {"kind": "vrm", "phases": [phase]}}}
    return {
        "schema": "prism.sim.setup",
        "version": "a0",
        "name": "power-tree",
        "bundle": {"board_id": "main", "sha256": sha256_file(BOARD)},
        # C4 is an empty footprint
        "components": {**fitted, "main:C4": {"source": "ignored"}, "main:U2": regulator},
        "rails": [
            {"id": "vdd", "net": "main:VDD", "voltage_v": RAIL_V, "tolerance_pct": 5, "limits": {"ripple_pct": RIPPLE_PCT}}
        ],
        "terminals": [_terminal("t-u1", "U1", pins), _terminal("t-u2", "U2", pins)],
        "sources": [{"id": "s-u2", "rail": "vdd", "terminal": "t-u2", "component": "main:U2"}],
        "loads": [
            {
                "id": "u1",
                "rail": "vdd",
                "terminal": "t-u1",
                "current_a": 4.0,
                "distribution": "uniform",
                "component": "main:U1",
                "step": {"amplitude_a": STEP_A, "rise_time_s": RISE_S},
            }
        ],
        "converters": [],
        "probes": [],
        "library": [
            {"id": "c10u", "part": "10u", "model": _capacitor(1e-5, 0.004, 4e-10), "max_voltage_v": 6.3},
            {"id": "c1u", "part": "1u", "model": _capacitor(1e-6, 0.008, 4e-10), "max_voltage_v": 6.3},
            {"id": "c-weak", "part": "0.5 V part", "model": _capacitor(1e-4, 0.001, 1e-10), "max_voltage_v": 0.5},
        ],
        "analyses": [
            {
                "id": "z",
                "kind": "pi-ac",
                "rails": ["vdd"],
                "loads": [{"id": "u1", "part": "U1", "rail": "vdd"}],
                "settings": {"points": 100},
            },
            {"id": "droop", "kind": "pdn-transient", "impedance": "z"},
            {
                "id": "caps",
                "kind": "decoupling",
                "impedance": "z",
                "settings": {"optimiser": {"objective": "min-violation", "count": 4}},
            },
        ],
    }


def _changed(setup, changes):
    """``setup`` with the proposed parts fitted."""
    out = copy.deepcopy(setup)
    models = {part["id"]: part["model"] for part in setup["library"]}
    for change in changes:
        ref = f"main:{change['site']}"
        out["components"][ref] = (
            {"source": "override", "model": models[change["part"]]} if "part" in change else {"source": "ignored"}
        )
    return out


def _curve(result, field):
    found = next(f for f in result["fields"] if f["id"] == field)
    return [complex(re, im) for re, im in zip(found["values"]["re"], found["values"]["im"], strict=True)]


def _points(result, field):
    axis = next(f for f in result["fields"] if f["id"] == field)["axes"][0]["values"]
    return dict(zip(axis, _curve(result, field), strict=True))


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    worker, root = cargo_binary("sim-worker", "sim-worker"), tmp_path_factory.mktemp("tree")
    setup = _setup()

    def ask(document, analysis, name):
        result = run_worker(worker, BOARD, document, root / name, analysis, root / "cache")
        assert result["status"] == "succeeded", result["_progress_tail"]
        return result

    out = {a: ask(setup, a, a) for a in ("z", "caps", "droop")}
    proposed = out["caps"]["summary"]["optimisation"]["changes"]
    out["refit"] = ask(_changed(setup, proposed), "z", "refit")
    return out


def test_the_target_comes_from_the_step_and_the_ripple(answers):
    target = answers["caps"]["summary"]["loads"][0]["tree_target"]
    assert target["z_ohm"] == pytest.approx(RAIL_V * RIPPLE_PCT / 100 / STEP_A)
    assert target["f_max_hz"] == pytest.approx(0.35 / RISE_S)
    # one solves the board at the peaks, the other reads between solved points
    margins = [answers[a]["summary"]["loads"][0]["worst_margin_db"] for a in ("z", "caps")]
    assert margins[0] == pytest.approx(margins[1], abs=0.05)


def test_proposed_capacitors_do_on_the_board_what_was_promised(answers):
    caps, refit = answers["caps"], answers["refit"]
    best = caps["summary"]["optimisation"]
    assert best["score"]["worst_margin_db"] > caps["summary"]["score"]["worst_margin_db"] + 1.0
    assert "C4" in {change["site"] for change in best["changes"]}
    # a part below the rail's voltage is never proposed
    steps = caps["summary"]["suggestions"] + best["steps"] + best["front"]
    assert not {c.get("part") for step in steps for c in step["changes"]} & {"c-weak"}
    # the solved frequencies of the check are among the search's
    promised, solved = _points(caps, "z-u1-proposed"), _points(refit, "z-u1")
    shared = promised.keys() & solved.keys()
    assert len(shared) >= 90
    assert max(abs(promised[f] - solved[f]) / abs(solved[f]) for f in shared) < 1e-3
    assert refit["summary"]["loads"][0]["worst_margin_db"] == pytest.approx(best["score"]["worst_margin_db"], abs=0.05)


def test_the_droop_settles_to_the_resistance_of_the_path(answers):
    load = answers["droop"]["summary"]["loads"][0]
    wave = next(f for f in answers["droop"]["fields"] if f["id"] == "v-u1")["values"]["values"]
    path = _curve(answers["z"], "z-u1")[0].real
    assert path > R0
    assert wave[0] == load["start_v"]
    assert load["start_v"] - wave[-1] == pytest.approx(STEP_A * path, rel=0.03)
    # no waveform inside the step's bounds does more harm than the worst case
    assert load["worst_case"]["droop_v"] >= load["step"]["droop_v"] * 0.999
    assert load["step"]["droop_v"] >= STEP_A * path * 0.97
    assert math.isfinite(load["worst_case"]["overshoot_v"])
