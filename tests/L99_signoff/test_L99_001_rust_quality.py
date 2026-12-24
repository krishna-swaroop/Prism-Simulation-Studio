"""L99: formatting, lints, rustdoc, and structural hygiene."""

from rack_commands import run_lane


def test_cargo_fmt() -> None:
    run_lane("cargo-fmt")


def test_cargo_clippy() -> None:
    run_lane("cargo-clippy")


def test_cargo_doc() -> None:
    run_lane("cargo-doc")


def test_rust_structural_hygiene() -> None:
    run_lane("rust-structural-hygiene")
