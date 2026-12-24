"""L2: a rail behind a shunt is held, fed and judged through it.

The board is the committed ``cmp-rail-link``: a regulator ``U1`` and ``C1`` on
VIN, the shunt ``R1`` from VIN to VOUT, and ``C2``, ``C3`` and the load ``U2``
on VOUT.
"""

import copy
import json
import zipfile

import pytest

from pi_handcalc.tools import ROOT, cargo_binary, run_worker, sha256_file

BOARD = ROOT / "fixtures" / "compare" / "cmp-rail-link" / "board.prism"
STEP_A, R0, SHUNT = 1.0, 2e-3, 10e-3


def _capacitor(farad, ohm, henry):
    ac = {"kind": "rlc", "capacitance_f": farad, "esr_ohm": ohm, "esl_h": henry, "dielectric": "x5r"}
    return {"source": "override", "model": {"kind": "capacitor", "ac": ac}}


def _shunt(ohm):
    return {"source": "override", "model": {"kind": "shunt", "ac": {"kind": "series", "resistance_ohm": ohm, "inductance_h": 5e-10}}}


def _setup():
    with zipfile.ZipFile(BOARD) as archive:
        nets = json.loads(archive.read("design.json"))["nets"]
    pins = {t["designator"]: {} for net in nets for t in net["terminals"]}
    for net in nets:
        for t in net["terminals"]:
            pins[t["designator"]].setdefault(net["name"], []).append(f"main:{t['designator']}.{t['pin']}")

    def terminal(name, part, rail):
        return {"id": name, "positive": pins[part][rail], "reference": pins[part].get("GND", [])}

    phase = {"percent": 100, "r0_ohm": R0, "l_out_h": 5e-9, "r_flat_ohm": 0.0, "l_skew_h": 0.0}
    regulator = {"source": "override", "model": {"kind": "regulator", "ac": {"kind": "vrm", "phases": [phase]}}}
    limits = {"voltage_v": 1.0, "tolerance_pct": 5, "limits": {"ripple_pct": 3.0}}
    return {
        "schema": "prism.sim.setup",
        "version": "a0",
        "name": "rail-link",
        "bundle": {"board_id": "main", "sha256": sha256_file(BOARD)},
        "components": {
            "main:U1": regulator,
            "main:R1": _shunt(SHUNT),
            "main:C1": _capacitor(1e-5, 0.004, 4e-10),
            "main:C2": _capacitor(1e-5, 0.004, 4e-10),
            "main:C3": _capacitor(1e-6, 0.008, 4e-10),
        },
        "rails": [{"id": "in", "net": "main:VIN", **limits}, {"id": "out", "net": "main:VOUT", **limits}],
        "terminals": [terminal("t-u1", "U1", "VIN"), terminal("t-r1-in", "R1", "VIN"), terminal("t-r1-out", "R1", "VOUT"),
                      terminal("t-u2", "U2", "VOUT")],
        "sources": [{"id": "s-u1", "rail": "in", "terminal": "t-u1", "component": "main:U1"},
                    {"id": "s-r1", "rail": "out", "terminal": "t-r1-out", "component": "main:R1"}],
        "loads": [{"id": "u2", "rail": "out", "terminal": "t-u2", "current_a": 2.0, "distribution": "uniform",
                   "component": "main:U2", "step": {"amplitude_a": STEP_A, "rise_time_s": 20e-9}}],
        "converters": [{"id": "r1", "component": "main:R1", "input_rail": "in", "input_terminal": "t-r1-in",
                        "output_source": "s-r1", "kind": "linear"}],
        "probes": [],
        "analyses": [
            {"id": "dc", "kind": "dc-drop", "rails": ["in", "out"]},
            {"id": "z", "kind": "pi-ac", "rails": ["out", "in"], "loads": [{"id": "u2", "part": "U2", "rail": "out"}],
             "settings": {"points": 80}},
            {"id": "droop", "kind": "pdn-transient", "impedance": "z"},
            {"id": "caps", "kind": "decoupling", "impedance": "z"},
        ],
    }


def _sweep(result, field):
    found = next(f for f in result["fields"] if f["id"] == field)
    at, values = found["axes"][0]["values"], found["values"]
    return {f: complex(re, im) for f, re, im in zip(at, values["re"], values["im"], strict=True)}


def _curve(result, field):
    return list(_sweep(result, field).values())


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    worker, root = cargo_binary("sim-worker", "sim-worker"), tmp_path_factory.mktemp("link")

    def run(document, analysis, name):
        return run_worker(worker, BOARD, document, root / name, analysis, root / "cache")

    return run


@pytest.fixture(scope="module")
def answers(ask):
    out = {a: ask(_setup(), a, a) for a in ("z", "droop", "caps")}
    for a, result in out.items():
        assert result["status"] == "succeeded", (a, result["_progress_tail"])
    return out


def test_the_shunt_is_in_the_path_to_the_regulator(answers, ask):
    behind = _curve(answers["z"], "z-u2")[0].real
    # the rest is the planes and the vias under the parts
    assert R0 + SHUNT < behind < R0 + SHUNT + 6e-3
    # ten times less shunt is that much less path, to the digit
    setup = _setup()
    setup["components"]["main:R1"] = _shunt(SHUNT / 10)
    nearer = _curve(ask(setup, "z", "nearer"), "z-u2")[0].real
    assert behind - nearer == pytest.approx(0.9 * SHUNT, rel=2e-2)


def test_the_dc_drop_counts_what_the_shunt_drops(ask):
    result = ask(_setup(), "dc", "dc")
    assert result["status"] == "succeeded", result["_progress_tail"]
    shunt, load = result["summary"]["converters"][0], result["summary"]["loads"][0]
    assert shunt["input_current_a"] == pytest.approx(2.0) == pytest.approx(shunt["output_current_a"])
    assert shunt["input_voltage_v"] - shunt["output_voltage_v"] == pytest.approx(2.0 * SHUNT, rel=1e-4)
    assert shunt["loss_w"] == pytest.approx(4.0 * SHUNT, rel=1e-4)
    assert 2.0 * SHUNT < load["max_drop_v"] < 2.0 * (SHUNT + 6e-3)


def test_the_droop_settles_to_the_path_through_the_shunt(answers):
    load = answers["droop"]["summary"]["loads"][0]
    wave = next(f for f in answers["droop"]["fields"] if f["id"] == "v-u2")["values"]["values"]
    path = _curve(answers["z"], "z-u2")[0].real
    assert load["start_v"] - wave[-1] == pytest.approx(STEP_A * path, rel=0.03)


def test_a_regulator_that_senses_behind_the_shunt_makes_up_for_it(ask):
    setup = _setup()
    setup["sources"][0]["sense_terminal"] = "t-u2"
    result = ask(setup, "z", "sensed")
    assert not [f for f in result["summary"]["findings"] if f["kind"] == "sense_ignored"]
    assert _curve(result, "z-u2")[0].real == pytest.approx(R0, rel=2e-2)


def test_parts_attached_beside_the_shunt_equal_parts_solved_with_it(answers):
    # one check solves every part in the board's matrix, the other attaches
    # all but the shunt to the solved ports
    attached, solved = _sweep(answers["caps"], "z-u2"), _sweep(answers["z"], "z-u2")
    # each adds frequencies of its own between those both solve
    shared = attached.keys() & solved.keys()
    assert len(shared) >= 80
    assert max(abs(attached[f] - solved[f]) / abs(solved[f]) for f in shared) < 1e-3
    sites = {part["site"] for part in answers["caps"]["summary"].get("sites", [])}
    assert "R1" not in sites


def test_a_shunt_without_a_model_is_named(ask):
    setup = copy.deepcopy(_setup())
    del setup["components"]["main:R1"]
    result = ask(setup, "z", "open")
    found = [f for f in result["summary"]["findings"] if f["kind"] == "unmodelled_regulator"]
    assert [f["objects"] for f in found] == [["main:R1"]] or [f["objects"] for f in found] == [["R1"]]
