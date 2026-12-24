"""L99: the dev-std governance audit passes."""

from rack_commands import run_lane


def test_dev_std_audit() -> None:
    run_lane("dev-std-audit")
