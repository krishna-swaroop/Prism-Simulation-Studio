"""L2: the network a check writes gives its own impedances back.

The board is ``cmp-rail-link`` (``test_L2_005_rail_links``). The file is read
here by a few lines of Python, not by the engine's own reader.
"""

import cmath
import math

import numpy as np
import pytest

from pi_handcalc.tools import cargo_binary, run_worker, sha256_file
from test_L2_005_rail_links import BOARD, R0, _setup, _sweep

L_OUT = 5e-9
CAPACITORS = {"C1": (1e-5, 0.004, 4e-10), "C2": (1e-5, 0.004, 4e-10), "C3": (1e-6, 0.008, 4e-10)}


def _read(path):
    """Port names, option line, frequencies and matrices of a version 1 file."""
    names, option, values = [], None, []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("! Port["):
            names.append(line.split(" = ", 1)[1])
        elif line.startswith("#"):
            option = line.split()
        elif not line.startswith("!"):
            values += [float(word) for word in line.split()]
    n = len(names)
    points = np.array(values).reshape(-1, 1 + 2 * n * n)
    matrices = (points[:, 1::2] + 1j * points[:, 2::2]).reshape(-1, n, n)
    # two ports are written 11 21 12 22
    return names, option, points[:, 0], matrices.transpose(0, 2, 1) if n == 2 else matrices


def _asking(network):
    setup = _setup()
    for part in CAPACITORS:
        setup["components"][f"main:{part}"]["model"]["ac"]["dielectric"] = "none"
    if network is not None:
        setup["analyses"][1]["network"] = network
    return setup


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    worker, root = cargo_binary("sim-worker", "sim-worker"), tmp_path_factory.mktemp("network")

    def run(network, name):
        return run_worker(worker, BOARD, _asking(network), root / name, "z", root / "cache"), root / name

    return run


def _file(answer):
    result, root = answer
    assert result["status"] == "succeeded", result["_progress_tail"]
    network, [artifact] = result["summary"]["network"], result["artifacts"]
    assert (artifact["kind"], artifact["path"]) == ("touchstone", network["path"])
    assert sha256_file(root / network["path"]) == artifact["sha256"]
    return network, _read(root / network["path"])


def _part(name, f):
    w = 2j * math.pi * f
    if name == "U1":
        return R0 + w * L_OUT
    farad, ohm, henry = CAPACITORS[name]
    return ohm + w * henry + 1 / (w * farad)


def test_the_bare_board_with_the_parts_put_on_is_the_check(ask):
    answer = ask({}, "bare")
    network, (names, option, freqs, s) = _file(answer)
    assert network["path"].endswith("z.s5p")
    assert option == ["#", "Hz", "S", "RI", "R", "50"]
    assert names == [p["name"] for p in network["ports"]] == ["U2@VOUT", "U1@VIN", "C2@VOUT", "C3@VOUT", "C1@VIN"]
    assert [p["role"] for p in network["ports"]] == ["load", "regulator", "site", "site", "site"]
    assert [p["rail"] for p in network["ports"]] == ["out", "in", "out", "out", "in"]
    assert network["points"] == len(freqs) == 80
    assert network["largest_gain"] <= 1 + 1e-12
    assert network["largest_gain"] == pytest.approx(max(np.linalg.svd(m, compute_uv=False)[0] for m in s), abs=1e-12)
    assert network["asymmetry"] < 1e-10
    defaults = {d["path"]: d["value"] for d in answer[0]["realization"]["defaults"]}
    assert (defaults["/network/board"], defaults["/network/parameter"], defaults["/network/reference_ohm"]) == ("bare", "s", 50)
    # each part's reflection at its port: what a circuit simulator does
    solved = _sweep(answer[0], "z-u2")
    for f, m in zip(freqs, s, strict=True):
        z = np.array([_part(p["part"], f) for p in network["ports"][1:]])
        ends = np.diag((z - 50) / (z + 50))
        back = m[0, 0] + m[0, 1:] @ np.linalg.solve(np.eye(4) - ends @ m[1:, 1:], ends @ m[1:, 0])
        # the check solves the parts in the board's matrix, at 1 % steps of theirs
        assert cmath.isclose(50 * (1 + back) / (1 - back), solved[f], rel_tol=1e-3), f


def test_the_fitted_board_is_the_checks_own_curve(ask):
    answer = ask({"board": "fitted", "parameter": "z", "reference_ohm": 0.1}, "fitted")
    network, (names, option, freqs, z) = _file(answer)
    assert names == ["U2@VOUT"]
    assert option == ["#", "Hz", "Z", "RI", "R", "0.1"]
    solved = _sweep(answer[0], "z-u2")
    assert list(freqs) == sorted(solved)
    assert all(cmath.isclose(m[0, 0] * 0.1, solved[f], rel_tol=1e-13) for f, m in zip(freqs, z, strict=True))
    assert network["ports"] == [{"name": "U2@VOUT", "part": "U2", "rail": "out", "role": "load"}]


def test_chosen_ports_are_the_same_network_with_the_others_open(ask):
    _, (_, _, _, every) = _file(ask({"parameter": "z"}, "every"))
    _, (names, _, _, two) = _file(ask({"parameter": "z", "parts": ["C1", "U2"]}, "two"))
    assert names == ["U2@VOUT", "C1@VIN"]
    assert np.array_equal(two, every[:, [[0], [4]], [0, 4]])
    result, _ = ask({"parts": ["C9"]}, "none")
    assert (result["status"], result["failure"]["code"]) == ("failed", "network-port")


def test_a_check_that_does_not_ask_is_as_before(ask):
    (without, root), (asked, _) = ask(None, "without"), ask({}, "asked")
    assert without["artifacts"] == [] and "network" not in without["summary"]
    assert not list(root.glob("out/**/*.s*p"))
    assert without["fields"] == asked["fields"]
    del asked["summary"]["network"]
    for summary in (without["summary"], asked["summary"]):
        del summary["extraction"]
    assert without["summary"] == asked["summary"]
