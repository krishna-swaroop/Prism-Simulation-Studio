"""L99: TypeSpec projections are fresh and pass conformance."""

from rack_commands import run_lane


def test_contracts_signoff() -> None:
    run_lane("contracts-signoff")
