"""L2: sim-worker on each DC hand-calculation bundle against its closed form.

A miss is reported with both numbers; tolerances are fixed in the case
definitions (pi_handcalc.dc_cases) with their basis, and are not tuned to
results.
"""

import json

import pytest
from conftest import DC_NAMES

from pi_handcalc.dc_cases import RHO, T
from pi_handcalc.fixtures import FIXTURE_DIR
from pi_handcalc.tools import cargo_binary, read_item_pack, run_worker


@pytest.fixture(scope="module")
def worker():
    return cargo_binary("sim-worker", "sim-worker")


def _rel(got, want):
    return (got - want) / want


@pytest.mark.parametrize("name", DC_NAMES)
def test_dc_engine_meets_the_closed_form(name, worker, tmp_path):
    directory = FIXTURE_DIR / name
    side = json.loads((directory / "expected.json").read_text(encoding="utf-8"))
    setup = json.loads((directory / "setup.json").read_text(encoding="utf-8"))
    result = run_worker(worker, directory / "board.prism", setup, tmp_path)
    assert result["status"] == "succeeded", result["_progress_tail"]
    assert not result.get("warnings"), result["warnings"]

    for conductor in result["realization"]["conductors"]:
        assert conductor["effective_resistivity_ohm_m"] == pytest.approx(RHO, rel=1e-6)
        assert conductor["thickness_m"] == pytest.approx(T, rel=1e-9)
    # Every default is recorded once; the run-wide plating always assumes
    # the engine-default copper (sim-adr-0016).
    paths = [d["path"] for d in result["realization"]["defaults"]]
    assert len(paths) == len(set(paths)), paths
    assert "/materials/conductor/conductivity_s_per_m" in paths

    expected, tol = side["expected"], side["tolerance"]["relative"]
    drop = result["summary"]["loads"][0]["max_drop_v"]
    error = _rel(drop, expected["load_drop_v"])
    print(f"{name}: drop {drop:.9e} V, expected {expected['load_drop_v']:.9e} V, error {100 * error:+.4f} %, tolerance {100 * tol:.2f} %")
    assert abs(error) <= tol

    for probe in result["summary"]["probes"]:
        want = 1.0 - expected["probe_voltages_v"][probe["probe"]]
        assert abs(_rel(1.0 - probe["voltage_v"], want)) <= tol, probe

    if "via_currents_a" in expected:
        got = sorted(read_item_pack(tmp_path / "out" / "via_current_a.qpack").values())
        want = sorted(expected["via_currents_a"])
        print(f"{name}: via currents {got} expected {want}")
        assert len(got) == len(want)
        assert all(abs(_rel(g, w)) <= tol for g, w in zip(got, want))
