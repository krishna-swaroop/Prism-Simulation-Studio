"""L2: hand-calculation fixtures are complete, reproducible and consistent with their bundles."""

import json
import re
import zipfile

import pytest
from conftest import AC_NAMES, DC_NAMES

from pi_handcalc.fixtures import FIXTURE_DIR, SIDECAR_SCHEMA, SIDECAR_VERSION, sidecar, write_case
from pi_handcalc.kicad import write_project
from pi_handcalc.tools import ROOT, cargo_binary, kicad_cli, kicad_cli_version, sha256_file

NAMES = DC_NAMES + AC_NAMES
REQUIRED = {"schema", "version", "case", "kind", "description", "generator", "sources", "bundle", "expected", "tolerance"}


def _sidecar(name):
    return json.loads((FIXTURE_DIR / name / "expected.json").read_text(encoding="utf-8"))


def _manifest(name):
    with zipfile.ZipFile(FIXTURE_DIR / name / "board.prism") as archive:
        return json.loads(archive.read("bundle.json"))


def _same(a, b, at="$"):
    """Equal, with numbers to 1e-9: the last digits depend on the maths library."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), at
        for k in a:
            _same(a[k], b[k], f"{at}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{at}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        # the difference of two nearly equal numbers is only as good as they are
        spread = at.endswith("spread_of_last_two")
        assert a == pytest.approx(b, rel=0 if spread else 1e-9, abs=1e-9 if spread else 0), at
    else:
        assert a == b, at


def test_every_case_has_a_fixture_and_nothing_else():
    assert sorted(p.name for p in FIXTURE_DIR.iterdir() if p.is_dir()) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_project_files_reproduce_from_the_generator(name, cases, tmp_path):
    _, case = cases[name]
    for path in write_project(case.board, tmp_path).values():
        assert path.read_bytes() == (FIXTURE_DIR / name / path.name).read_bytes(), path.name
    if hasattr(case, "setup"):
        assert json.loads((FIXTURE_DIR / name / "setup.json").read_text(encoding="utf-8")) == case.setup()


@pytest.mark.parametrize("name", NAMES)
def test_sidecar_is_complete_and_reproduces(name, cases):
    kind, case = cases[name]
    side = _sidecar(name)
    assert REQUIRED <= side.keys()
    assert (side["schema"], side["version"], side["case"], side["kind"]) == (SIDECAR_SCHEMA, SIDECAR_VERSION, name, kind)
    _same(json.loads(json.dumps(sidecar(case, FIXTURE_DIR / name, side["bundle"], kind))), side)
    for entry in side["sources"].values():
        assert entry["sha256"] == sha256_file(FIXTURE_DIR / name / entry["path"])
    assert side["bundle"]["sha256"] == sha256_file(FIXTURE_DIR / name / "board.prism")


@pytest.mark.parametrize("name", NAMES)
def test_bundle_carries_the_committed_sources_and_passed_cross_check(name):
    manifest = _manifest(name)
    side = _sidecar(name)
    # the ground of a board without a ground pin on its sheet is the only thing the check may note
    noted = {w["code"] for w in manifest["cross_check"]["warnings"]}
    assert noted <= {"board-net-not-in-schematic"}
    assert manifest["cross_check"]["status"] == ("passed-with-warnings" if noted else "passed")
    assert manifest["fill_provenance"] == "refilled"
    assert manifest["kicad_cli_version"] == side["bundle"]["zone_refill"]
    members = {m["path"]: m["sha256"] for m in manifest["members"]}
    for entry in side["sources"].values():
        assert members[f"sources/{entry['path']}"] == entry["sha256"]


def test_bundles_were_built_by_the_pinned_materializer():
    lib = (ROOT / "src" / "prism-bundle" / "src" / "lib.rs").read_text(encoding="utf-8")
    pinned = re.search(r'MATERIALIZER_REVISION: &str = "([0-9a-f]+)"', lib).group(1)
    for name in NAMES:
        assert _sidecar(name)["bundle"]["builder"]["materializer_revision"] == pinned, name
        assert _manifest(name)["materializer"]["revision"] == pinned, name


def _members(path):
    """Every member's bytes, the manifest without the version of the tool that wrote it."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members["bundle.json"])
    del manifest["created_by"]["version"]
    return members | {"bundle.json": manifest}


def test_bundles_rebuild_byte_for_byte(cases, tmp_path):
    """Needs kicad-cli at the recorded version; skipped otherwise (the bundles are committed)."""
    cli = kicad_cli()
    recorded = {_sidecar(n)["bundle"]["zone_refill"] for n in NAMES}
    if cli is None or {kicad_cli_version(cli)} != recorded:
        pytest.skip(f"kicad-cli {sorted(recorded)} not available")
    cargo_binary("prism-bundle", "prism-bundle")
    for name in NAMES:
        kind, case = cases[name]
        write_case(case, kind, bundle=True, root=tmp_path)
        rebuilt, committed = (_members(root / name / "board.prism") for root in (tmp_path, FIXTURE_DIR))
        assert rebuilt == committed, name
