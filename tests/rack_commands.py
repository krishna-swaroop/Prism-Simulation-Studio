"""Run the command lanes declared in tests/rack.toml from pytest strata.

tests/rack.toml is the single declaration of each Cargo/contract/governance
command; strata execute them by id so the declared surface and the executed
surface cannot drift.
"""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def declared_command(lane_id: str) -> str:
    """Return the command declared for ``lane_id`` in tests/rack.toml."""
    data = tomllib.loads((ROOT / "tests" / "rack.toml").read_text(encoding="utf-8"))
    for lane in data.get("subtests", []):
        if lane.get("id") == lane_id:
            return str(lane["command"])
    raise KeyError(f"lane {lane_id!r} is not declared in tests/rack.toml")


def run_lane(lane_id: str) -> None:
    """Run a declared lane from the repository root and fail on non-zero exit."""
    command = declared_command(lane_id)
    result = subprocess.run(
        command,
        shell=True,
        cwd=ROOT,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"{lane_id} failed ({command})\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    )
