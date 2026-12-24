"""L0: the workspace compiles and its Rust tests pass."""

from rack_commands import run_lane


def test_cargo_check() -> None:
    run_lane("cargo-check")


def test_cargo_test() -> None:
    run_lane("cargo-test")


def test_cargo_doctest() -> None:
    run_lane("cargo-doctest")
