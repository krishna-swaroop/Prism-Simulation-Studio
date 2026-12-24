"""L1: PEEC partial-inductance oracles and their fixtures."""

import hashlib
import math

import numpy as np
import pytest

from pi_oracles import peec_cases
from pi_oracles.export import SIDECAR_SCHEMA, SIDECAR_VERSION, canonical_hash, read_fixture
from pi_oracles.inductance import bar_mutual_inductance, filament_mutual_inductance, round_wire_self_partial
from pi_oracles.peec import box_pair_quadrature, coaxial_barrel_mutual, collinear_filaments, disjoint_barrel_mutual

DIR = peec_cases.FIXTURE_DIR
EXPECTED = {"bar-self", "parallel-filaments", "barrel", "box-pairs", "barrel-pairs"}
REQUIRED = {"schema", "version", "case", "description", "oracle", "parameters", "columns", "generator", "date", "input_hash", "csv_sha256", "convergence", "notes"}
MM = 1e-3


def test_every_expected_fixture_is_present_and_nothing_else():
    assert {p.stem for p in DIR.glob("*.csv")} == EXPECTED
    assert {p.stem for p in DIR.glob("*.json")} == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_sidecar_is_complete_and_hashes_match(name):
    path = DIR / f"{name}.csv"
    header, values, side = read_fixture(path)
    assert REQUIRED <= side.keys()
    assert side["schema"] == SIDECAR_SCHEMA and side["version"] == SIDECAR_VERSION
    assert header == [c["name"] for c in side["columns"]]
    assert side["input_hash"] == canonical_hash(side["parameters"])
    assert side["csv_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert values.shape[1] == len(header) and len(values) > 0


def test_box_quadrature_matches_hoer_love_for_solid_bars():
    # Rows whose transverse extents are all non-zero: the closed form exists.
    for label, a, b in peec_cases.BOX_CASES:
        if all(e[1] > e[0] for body in (a, b) for e in body[1:]):
            assert box_pair_quadrature(a, b) == pytest.approx(bar_mutual_inductance(a, b), rel=5e-11), label


def test_sheet_quadrature_is_the_thin_bar_limit():
    sheet = ((0.0, MM), (0.0, MM), (0.0, 0.0))
    other = ((0.0, MM), (MM, 2 * MM), (0.0, 0.0))
    thin = lambda box, t: (box[0], box[1], (0.0, t))  # noqa: E731
    exact = box_pair_quadrature(sheet, other)
    # A bar of thickness t differs from the sheet by O(t) (logarithmic kernel).
    errors = [abs(bar_mutual_inductance(thin(sheet, t), thin(other, t)) / exact - 1) for t in (1e-5, 1e-6, 1e-7)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-6


def test_collinear_filament_limit_is_continuous():
    s1, s2 = (0.0, MM), (MM, 3 * MM)
    limit = collinear_filaments(s1, s2)
    assert filament_mutual_inductance(1e-12, s1, s2) == pytest.approx(limit, rel=1e-7)
    with pytest.raises(ValueError):
        collinear_filaments((0.0, MM), (0.5 * MM, 2 * MM))


def test_coaxial_thin_tube_tends_to_the_thin_wire_self_inductance():
    length, r = MM, 1e-3 * MM
    tube = coaxial_barrel_mutual((0.0, length), (r, r), (0.0, length), (r, r))
    # Ring mean of d is 4r/pi instead of r: L_tube - L_wire,ext = mu0/(2 pi) (4/pi - 1) r + O(r^2/l).
    wire = round_wire_self_partial(length, r, internal=False)
    shift = 4e-7 * (4 / math.pi - 1) * r / 2
    assert tube == pytest.approx(wire + shift, rel=1e-9)


def test_solid_wire_carries_the_internal_inductance():
    length, r = MM, 1e-3 * MM
    solid = coaxial_barrel_mutual((0.0, length), (0.0, r), (0.0, length), (0.0, r))
    wire = round_wire_self_partial(length, r, internal=True)
    assert solid == pytest.approx(wire, rel=2e-6)


def test_disjoint_barrels_far_apart_tend_to_axis_filaments():
    span, radii, d = (0.0, MM), (0.05 * MM, 0.1 * MM), 50 * MM
    tensor = disjoint_barrel_mutual((0.0, 0.0), span, radii, (d, 0.0), span, radii)
    assert tensor == pytest.approx(filament_mutual_inductance(d, span, span), rel=1e-5)


def _rows(name):
    return read_fixture(DIR / f"{name}.csv")[1]


def test_cheap_fixtures_reproduce(tmp_path):
    for writer in (peec_cases.write_bars, peec_cases.write_filaments, peec_cases.write_box_pairs):
        csv_path, _ = writer(tmp_path)
        _, fresh, _ = read_fixture(csv_path)
        np.testing.assert_allclose(fresh, _rows(csv_path.stem), rtol=1e-12)


def test_barrel_fixture_reproduces(tmp_path):
    csv_path, _ = peec_cases.write_barrel(tmp_path)
    np.testing.assert_allclose(read_fixture(csv_path)[1], _rows("barrel"), rtol=1e-12)
