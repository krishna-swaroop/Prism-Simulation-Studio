"""L2: the DC engine's additions on each DC hand-calculation bundle.

Each case is run with the ``joule-loss`` output and one port per setup
terminal. Checked: the Joule field sums to the copper loss and the terminal
power balances it; port voltages agree with the load and probe
voltages measured the same way; ``R_dc`` is symmetric and positive
semi-definite, its source-to-load two-terminal resistance meets the case's
closed form within the case's tolerance, and on the plane-spreading board it
meets the image-method oracle and is reciprocal under port reordering
"""

import json

import numpy as np
import pytest
from conftest import DC_NAMES

from pi_handcalc.dc_cases import RHO, T
from pi_handcalc.fixtures import FIXTURE_DIR
from pi_handcalc.tools import cargo_binary, read_item_pack, run_worker
from pi_oracles.resistance import two_contact_spreading_resistance

MM = 1e-3


@pytest.fixture(scope="module")
def worker():
    return cargo_binary("sim-worker", "sim-worker")


def _with_additions(setup, order=None):
    """The case's setup asking for the Joule field and a port per terminal."""
    setup = json.loads(json.dumps(setup))
    ids = [t["id"] for t in setup["terminals"]]
    if order is not None:
        ids = [ids[k] for k in order]
    setup["ports"] = [{"id": f"p-{t.lower()}", "terminal": t, "grouping": "uniform"} for t in ids]
    analysis = setup["analyses"][0]
    analysis["ports"] = [p["id"] for p in setup["ports"]]
    outputs = analysis.setdefault("settings", {}).setdefault("outputs", {})
    outputs["fields"] = ["voltage", "joule-loss"]
    return setup


def _run(worker, name, tmp_path, order=None):
    directory = FIXTURE_DIR / name
    setup = json.loads((directory / "setup.json").read_text(encoding="utf-8"))
    result = run_worker(worker, directory / "board.prism", _with_additions(setup, order), tmp_path)
    assert result["status"] == "succeeded", result["_progress_tail"]
    assert not result.get("warnings"), result["warnings"]
    return setup, result


def _two_terminal(matrix, ports, a, b):
    i, j = ports.index(a), ports.index(b)
    return matrix[i][i] + matrix[j][j] - 2 * matrix[i][j]


@pytest.mark.parametrize("name", DC_NAMES)
def test_dc_additions_meet_the_closed_form(name, worker, tmp_path):
    setup, result = _run(worker, name, tmp_path)
    summary, solver = result["summary"], result["realization"]["solver"]
    side = json.loads((FIXTURE_DIR / name / "expected.json").read_text(encoding="utf-8"))
    tol = side["tolerance"]["relative"]

    # The Joule field (copper fragments and barrels) is the copper loss.
    balance = summary["power_balance"]
    loss = summary["copper_loss_w"]
    joule_error = abs(balance["joule_loss_w"] - loss) / loss
    # Tellegen: sources - loads - loss = sum_k V_k r_k over the KCL residuals,
    # so the balance holds to the solve's KCL accuracy; |V_k| <= the rail.
    rail = max(abs(r["voltage_v"]) for r in setup["rails"])
    imbalance = balance["source_power_w"] - balance["load_power_w"] - balance["joule_loss_w"]
    bound = solver["max_kcl_error_a"] * solver["unknowns"] * rail
    print(
        f"{name}: joule {balance['joule_loss_w']:.9e} W vs copper loss {loss:.9e} W ({joule_error:.1e}); "
        f"sources {balance['source_power_w']:.9e} W, loads {balance['load_power_w']:.9e} W, "
        f"imbalance {imbalance:.2e} W ({imbalance / loss:+.1e} of the loss, bound {bound:.1e} W)"
    )
    assert joule_error <= 1e-9
    assert abs(imbalance) <= bound
    density = read_item_pack(tmp_path / "out" / "joule_loss_w_per_m2.qpack")
    assert density and all(v >= 0 for v in density.values())
    if (FIXTURE_DIR / name / "expected.json").read_text().count("via_currents_a"):
        via_power = read_item_pack(tmp_path / "out" / "via_power_w.qpack")
        assert via_power and all(v > 0 for v in via_power.values())

    # A port on a load's or probe's terminal reads what they read.
    voltages = {p["port"]: p["voltage_v"] for p in summary["ports"]}
    for load in summary["loads"]:
        terminal = next(l["terminal"] for l in setup["loads"] if l["id"] == load["load"])
        assert voltages[f"p-{terminal.lower()}"] == pytest.approx(load["min_voltage_v"], rel=1e-12)
    for probe in summary["probes"]:
        terminal = next(p["terminal"] for p in setup["probes"] if p["id"] == probe["probe"])
        assert voltages[f"p-{terminal.lower()}"] == pytest.approx(probe["voltage_v"], rel=1e-12)

    # R_dc symmetric, positive semi-definite, two-terminal = closed form.
    matrix = np.array(summary["port_resistance"]["r_ohm"])
    ports = summary["port_resistance"]["ports"]
    assert np.array_equal(matrix, matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    assert eigenvalues.min() >= -1e-12 * np.abs(matrix).max(), eigenvalues
    source = f"p-{setup['sources'][0]['terminal'].lower()}"
    load = f"p-{setup['loads'][0]['terminal'].lower()}"
    r = _two_terminal(matrix, ports, source, load)
    want = side["expected"]["resistance_ohm"]
    error = (r - want) / want
    print(f"{name}: R_dc two-terminal {r:.9e} ohm, closed form {want:.9e} ohm, error {100 * error:+.4f} %, tolerance {100 * tol:.2f} %")
    assert abs(error) <= tol


def test_plane_spreading_r_dc_meets_the_oracle_and_is_reciprocal(worker, tmp_path):
    name = "plane-spreading"
    _, forward = _run(worker, name, tmp_path / "forward")
    _, backward = _run(worker, name, tmp_path / "backward", order=[1, 0])
    side = json.loads((FIXTURE_DIR / name / "expected.json").read_text(encoding="utf-8"))
    p = side["expected"]["parameters"]
    oracle = two_contact_spreading_resistance(
        RHO,
        T,
        p["a_mm"] * MM,
        p["b_mm"] * MM,
        tuple(v * MM for v in p["contact_1_mm"]),
        tuple(v * MM for v in p["contact_2_mm"]),
        p["contact_radius_mm"] * MM,
    )
    rf = forward["summary"]["port_resistance"]
    rb = backward["summary"]["port_resistance"]
    r = _two_terminal(rf["r_ohm"], rf["ports"], "p-j1", "p-j2")
    error = (r - oracle) / oracle
    print(f"{name}: R_dc two-terminal {r:.9e} ohm, oracle {oracle:.9e} ohm, error {100 * error:+.4f} %")
    assert abs(error) <= side["tolerance"]["relative"]
    for a in rf["ports"]:
        for b in rf["ports"]:
            x = rf["r_ohm"][rf["ports"].index(a)][rf["ports"].index(b)]
            y = rb["r_ohm"][rb["ports"].index(a)][rb["ports"].index(b)]
            assert x == pytest.approx(y, rel=1e-12), (a, b)
