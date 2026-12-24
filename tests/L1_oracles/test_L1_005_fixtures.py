"""L1: committed oracle fixtures are complete, self-describing and reproducible."""

import hashlib
import json

import numpy as np
import pytest

from pi_oracles import cases
from pi_oracles.cavity import circular_cavity_resonances, rect_cavity_resonances
from pi_oracles.export import SIDECAR_SCHEMA, SIDECAR_VERSION, canonical_hash, csv_bytes, read_fixture, write_fixture

FIXTURES = sorted(cases.FIXTURE_DIR.glob("*.csv"))
EXPECTED = {c.name for c in cases.Z_CASES} | {"rect-resonances", "circular-resonances"}
REQUIRED = {"schema", "version", "case", "description", "oracle", "parameters", "columns", "generator", "date", "input_hash", "csv_sha256", "convergence", "notes"}


def test_every_expected_fixture_is_present_and_nothing_else():
    assert {p.stem for p in FIXTURES} == EXPECTED
    assert {p.stem for p in cases.FIXTURE_DIR.glob("*.json")} == EXPECTED


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_sidecar_is_complete_and_hashes_match(path):
    header, values, side = read_fixture(path)
    assert REQUIRED <= side.keys()
    assert side["schema"] == SIDECAR_SCHEMA and side["version"] == SIDECAR_VERSION
    assert side["case"] == path.stem
    assert header == [c["name"] for c in side["columns"]]
    assert all("unit" in c for c in side["columns"])
    assert all({"value", "unit"} <= p.keys() for p in side["parameters"].values())
    assert side["input_hash"] == canonical_hash(side["parameters"])
    assert side["csv_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert values.shape[1] == len(header) and len(values) > 0


@pytest.mark.parametrize("case", cases.Z_CASES, ids=lambda c: c.name)
def test_impedance_fixture_reproduces(case):
    _, values, side = read_fixture(cases.FIXTURE_DIR / f"{case.name}.csv")
    assert side["parameters"] == case.parameters()
    f = cases.frequencies()
    np.testing.assert_allclose(values[:, 0], f, rtol=1e-15)
    rows = slice(None, None, 40)
    z = case.evaluate(f[rows])
    stored = values[rows, 1::2] + 1j * values[rows, 2::2]
    np.testing.assert_allclose(stored, np.stack([z[:, 0, 0], z[:, 1, 0], z[:, 1, 1]], 1), rtol=1e-10)


@pytest.mark.parametrize("case", cases.Z_CASES, ids=lambda c: c.name)
def test_impedance_fixture_truncation_is_negligible(case):
    _, _, side = read_fixture(cases.FIXTURE_DIR / f"{case.name}.csv")
    worst = max(v["max"] for v in side["convergence"]["abs_db"].values())
    assert worst < 1e-4  # the engine is compared at 0.05 dB


def test_resonance_fixtures_reproduce():
    _, rect, _ = read_fixture(cases.FIXTURE_DIR / "rect-resonances.csv")
    expect = rect_cavity_resonances(cases.PLANE_A, cases.PLANE_B, cases.PAIR.eps_r, cases.RESONANCE_COUNT)
    np.testing.assert_allclose(rect, np.array(expect), rtol=1e-15)
    _, circ, _ = read_fixture(cases.FIXTURE_DIR / "circular-resonances.csv")
    expect = circular_cavity_resonances(cases.CIRCLE_RADIUS, cases.PAIR.eps_r, cases.RESONANCE_COUNT)
    np.testing.assert_allclose(circ, np.array(expect), rtol=1e-15)


def test_exporter_round_trip(tmp_path):
    cols = [{"name": "x", "unit": "m"}, {"name": "y", "unit": "ohm"}]
    rows = [[0.1, 1 / 3], [1e-300, -2.5e17]]
    params = {"p": {"value": 1.5, "unit": "m"}}
    csv_path, json_path = write_fixture(tmp_path, "t", columns=cols, rows=rows, parameters=params, oracle="o", case="t", description="d")
    header, values, side = read_fixture(csv_path)
    assert header == ["x", "y"]
    np.testing.assert_array_equal(values, np.array(rows))
    assert json.loads(json_path.read_text())["input_hash"] == canonical_hash(params)
    assert csv_path.read_bytes() == csv_bytes(cols, rows)
