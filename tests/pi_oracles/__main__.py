"""Regenerate the committed oracle fixtures: ``cd tests && uv run python -m pi_oracles [dir]``.

With a directory argument, the AC PDN fixtures go to ``dir``, the thermal ones
to ``dir/thermal`` and the PEEC kernel ones to ``dir/peec-loop``.
"""

import sys
from pathlib import Path

from . import peec_cases, thermal_cases
from .cases import FIXTURE_DIR, generate_all

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    paths = [
        *generate_all(out or FIXTURE_DIR),
        *thermal_cases.generate_all(out / "thermal" if out else thermal_cases.FIXTURE_DIR),
        *peec_cases.generate_all(out / "peec-loop" if out else peec_cases.FIXTURE_DIR),
    ]
    for path in paths:
        print(path)
