"""L1: thermal oracles and their committed fixtures."""

import hashlib

import numpy as np
import pytest

from pi_oracles import thermal_cases as cases
from pi_oracles.export import SIDECAR_SCHEMA, canonical_hash, read_fixture
from pi_oracles.thermal import (
    layered_column_resistance,
    parallel_conductivity,
    parallel_trace_conductivity,
    slab_temperature,
)

EXPECTED = {"layered-column", "parallel-traces"}


def test_parallel_conductivity_limits():
    assert parallel_conductivity(1.0, 390.0, 0.3) == 390.0
    assert parallel_conductivity(0.0, 390.0, 0.3) == 0.3
    assert parallel_conductivity(0.25, 4.0, 0.0) == 1.0


def test_layered_column_matches_slab_conduction():
    # One layer between fixed temperatures: q = dT / R, and the slab oracle
    # gives the same flux k dT / L per unit area.
    t, k, area = 1.6e-3, 0.3, 2e-6
    r = layered_column_resistance([t], [k], area)
    temps = slab_temperature(np.array([0.0, t]), t, k, left=("T", 50.0), right=("T", 20.0))
    flux = k * (temps[0] - temps[1]) / t
    assert 30.0 / r == pytest.approx(flux * area, rel=1e-12)


def test_layered_column_is_additive():
    a = layered_column_resistance([1e-4, 2e-4], [1.0, 0.5], 1e-6)
    b = layered_column_resistance([1e-4], [1.0], 1e-6) + layered_column_resistance([2e-4], [0.5], 1e-6)
    assert a == pytest.approx(b, rel=1e-15)


def test_trace_rule_bounds():
    along, across = parallel_trace_conductivity(0.3, 390.0, 0.8)
    assert across == 0.8
    assert along == pytest.approx(0.3 * 390.0 + 0.7 * 0.8, rel=1e-15)


def test_every_thermal_fixture_is_present_and_nothing_else():
    assert {p.stem for p in cases.FIXTURE_DIR.glob("*.csv")} == EXPECTED
    assert {p.stem for p in cases.FIXTURE_DIR.glob("*.json")} == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_sidecar_hashes(name):
    path = cases.FIXTURE_DIR / f"{name}.csv"
    header, values, side = read_fixture(path)
    assert side["schema"] == SIDECAR_SCHEMA and side["case"] == name
    assert header == [c["name"] for c in side["columns"]]
    assert side["input_hash"] == canonical_hash(side["parameters"])
    assert side["csv_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert values.shape == (1, 3)


def test_fixtures_reproduce(tmp_path):
    for path in cases.generate_all(tmp_path):
        if path.suffix == ".csv":
            assert path.read_bytes() == (cases.FIXTURE_DIR / path.name).read_bytes()


def test_trace_geometry_touches_no_y_face():
    for offset, width in cases.TRACES:
        assert 0 < offset and offset + width < cases.TRACE_CELL
    for kind, t, f, k in cases.COLUMN_ROWS:
        assert (f is None) == (kind != "conductor") and (k is None) == (kind == "conductor")
        assert round(t * 1e9) == pytest.approx(t * 1e9, abs=1e-6)
