"""L2: part tolerances leave normal results and fitted network export intact, and multi-drive noise maps obey superposition.

Uses the committed ``cmp-rail-link`` board (``test_L2_005_rail_links``).
"""

import cmath
import json
import shutil
import subprocess

import numpy as np
import pytest

from pi_handcalc.tools import cargo_binary, run_worker, sha256_file
from test_L2_005_rail_links import BOARD, _setup, _sweep
from test_L2_006_network_export import _read

TOL_FINDING_KINDS = {"tolerance_over_target", "tolerance_coarse_grid", "no_part_tolerance"}


def _tol_setup(*, tolerances=False, network=None, droop_tolerances=False):
    setup = _setup()
    # Give tolerances to C1 and C2; leave C3 and U1 unvaried.
    cap_tol = {
        "capacitance": {"low_pct": -20.0, "high_pct": 20.0},
        "esr": {"low_pct": -30.0, "high_pct": 50.0},
    }
    for part in ("C1", "C2"):
        setup["components"][f"main:{part}"]["model"]["tolerance"] = cap_tol
    setup["analyses"][1]["settings"]["tolerances"] = tolerances
    if network is not None:
        setup["analyses"][1]["network"] = network
    if droop_tolerances:
        setup["analyses"][2]["settings"] = {"tolerances": True}
    return setup


def _run_field(worker, setup, workspace, cache, field_req):
    inputs = workspace / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BOARD, inputs / "board.prism")
    (inputs / "setup.json").write_text(json.dumps(setup, indent=2), encoding="utf-8")
    job = {
        "schema": "prism.sim.job",
        "version": "a0",
        "job_id": setup["name"],
        "engine": {"id": "ac-cell"},
        "bundle": {"path": "input/board.prism", "sha256": sha256_file(inputs / "board.prism")},
        "setup": {"path": "input/setup.json", "sha256": sha256_file(inputs / "setup.json")},
        "analysis_id": "z",
        "mesh_cache_dir": str(cache),
        "field": field_req,
    }
    (workspace / "job.json").write_text(json.dumps(job), encoding="utf-8")
    done = subprocess.run([str(worker), "run", str(workspace / "job.json")], capture_output=True, text=True, check=False)
    result = json.loads((workspace / "out" / "result.json").read_text(encoding="utf-8"))
    result["_progress_tail"] = done.stdout.splitlines()[-3:]
    return result


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return cargo_binary("sim-worker", "sim-worker"), tmp_path_factory.mktemp("tol_noise")


def test_tolerances_leave_pi_ac_normal_results_unchanged(env):
    worker, root = env
    cache = root / "cache"
    off = run_worker(worker, BOARD, _tol_setup(tolerances=False), root / "z-off", "z", cache)
    on = run_worker(worker, BOARD, _tol_setup(tolerances=True), root / "z-on", "z", cache)
    assert off["status"] == "succeeded", off["_progress_tail"]
    assert on["status"] == "succeeded", on["_progress_tail"]
    assert "tolerances" not in off["summary"]
    tol = on["summary"]["tolerances"]
    assert "C3" in tol["unvaried_parts"]
    assert "C1" not in tol["unvaried_parts"] and "C2" not in tol["unvaried_parts"]
    assert tol["evaluations"] > 0

    # Curves outside z-*-worst must be identical.
    on_normal_fields = [f for f in on["fields"] if not f["id"].endswith("-worst")]
    assert on_normal_fields == off["fields"]
    assert any(f["id"] == "z-u2-worst" for f in on["fields"])

    # Summary and findings outside tolerances must be identical.
    on_normal_findings = [f for f in on["summary"]["findings"] if f["kind"] not in TOL_FINDING_KINDS]
    assert on_normal_findings == off["summary"]["findings"]
    for key in ("band", "validity_limit_hz", "loads", "parts", "modes", "couplings"):
        assert on["summary"][key] == off["summary"][key], key


def test_fitted_network_export_with_tolerances_matches_without(env):
    worker, root = env
    cache = root / "cache"
    net_req = {"board": "fitted", "parameter": "z", "reference_ohm": 0.1}
    off = run_worker(worker, BOARD, _tol_setup(tolerances=False, network=net_req), root / "net-off", "z", cache)
    on = run_worker(worker, BOARD, _tol_setup(tolerances=True, network=net_req), root / "net-on", "z", cache)
    assert off["status"] == "succeeded", off["_progress_tail"]
    assert on["status"] == "succeeded", on["_progress_tail"]
    assert "tolerances" in on["summary"]

    names_off, opt_off, freqs_off, z_off = _read(root / "net-off" / off["summary"]["network"]["path"])
    names_on, opt_on, freqs_on, z_on = _read(root / "net-on" / on["summary"]["network"]["path"])
    assert (names_on, opt_on) == (names_off, opt_off) == (["U2@VOUT"], ["#", "Hz", "Z", "RI", "R", "0.1"])
    assert np.array_equal(freqs_on, freqs_off)
    assert np.allclose(z_on, z_off, rtol=1e-13, atol=1e-15)

    # Also verify against the check's own z-u2 curve.
    solved = _sweep(on, "z-u2")
    assert all(cmath.isclose(m[0, 0] * 0.1, solved[f], rel_tol=1e-13) for f, m in zip(freqs_on, z_on, strict=True))


def test_droop_tolerances_preserve_normal_results_and_report_unvaried(env):
    worker, root = env
    cache = root / "cache"
    off = run_worker(worker, BOARD, _tol_setup(droop_tolerances=False), root / "d-off", "droop", cache)
    on = run_worker(worker, BOARD, _tol_setup(droop_tolerances=True), root / "d-on", "droop", cache)
    assert off["status"] == "succeeded", off["_progress_tail"]
    assert on["status"] == "succeeded", on["_progress_tail"]
    assert "tolerances" not in off["summary"]
    assert on["summary"]["loads"] == off["summary"]["loads"]
    assert on["fields"] == off["fields"]
    tol = on["summary"]["tolerances"]
    assert "C3" in tol["unvaried_parts"]
    assert tol["evaluations"] > 0
    assert tol["loads"][0]["worst_case"]["droop_v"] >= off["summary"]["loads"][0]["worst_case"]["droop_v"] - 1e-12


def test_multi_drive_plane_noise_maps_obey_superposition_and_bounds(env):
    worker, root = env
    cache = root / "cache"
    setup = _tol_setup(tolerances=False)
    # Leave C2 unmodelled (acting as a second switching chip) so single-drive
    # and two-drive runs share identical terminations on all other ports.
    del setup["components"]["main:C2"]
    freqs = [1e6, 2e7]
    drive_a = {"drive": "u2", "amplitude_a": 1.5, "phase_deg": 0.0}
    drive_b = {"drive": "C2", "amplitude_a": 0.8, "phase_deg": 90.0}

    res_a = _run_field(worker, setup, root / "fld-a", cache, {"drives": [drive_a], "frequencies_hz": freqs})
    res_b = _run_field(worker, setup, root / "fld-b", cache, {"drives": [drive_b], "frequencies_hz": freqs})
    res_ab = _run_field(worker, setup, root / "fld-ab", cache, {"drives": [drive_a, drive_b], "frequencies_hz": freqs})
    for r in (res_a, res_b, res_ab):
        assert r["status"] == "succeeded", r["_progress_tail"]
    maps_a = res_a["summary"]["field"]["maps"]
    maps_b = res_b["summary"]["field"]["maps"]
    maps_ab = res_ab["summary"]["field"]["maps"]
    assert len(maps_ab) == 2
    for ma, mb, mab in zip(maps_a, maps_b, maps_ab, strict=True):
        assert mab["max_v_bound_abs"] + 1e-12 >= mab["max_v_abs"]
        pa = {p["port"]: complex(p["v_re"], p["v_im"]) for p in ma["ports"]}
        pb = {p["port"]: complex(p["v_re"], p["v_im"]) for p in mb["ports"]}
        for p in mab["ports"]:
            v_ab = complex(p["v_re"], p["v_im"])
            v_sum = pa[p["port"]] + pb[p["port"]]
            assert cmath.isclose(v_ab, v_sum, rel_tol=1e-5, abs_tol=1e-9), (p["port"], v_ab, v_sum)
            bound_want = abs(pa[p["port"]]) + abs(pb[p["port"]])
            assert p["v_bound_abs"] == pytest.approx(bound_want, rel=1e-5, abs=1e-9)
