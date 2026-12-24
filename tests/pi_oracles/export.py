"""Write oracle curves as CSV fixtures with a JSON sidecar.

A fixture ``<name>.csv`` holds one header row of column names and rows of
numbers printed with 17 significant digits (round-trips float64). The sidecar
``<name>.json`` records what produced it::

    schema, version          sidecar format id and version
    case, description        what the curve is
    oracle                   dotted name of the oracle function
    parameters               {name: {"value": ..., "unit": ...}}
    columns                  [{"name": ..., "unit": ...}]
    generator                package name and version, python/numpy/scipy versions
    date                     ISO date of generation
    input_hash               sha256 of the canonical JSON of ``parameters``
    csv_sha256               sha256 of the CSV bytes
    convergence              truncation or other convergence evidence
    notes                    free text (assumptions, sources, caveats)
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from . import __version__

SIDECAR_SCHEMA = "prism.sim.oracle-fixture"
SIDECAR_VERSION = 1


def canonical_hash(obj) -> str:
    """sha256 of ``obj`` as canonical JSON (sorted keys, no spaces)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def csv_bytes(columns, rows) -> bytes:
    """CSV text of ``rows`` under the column names, 17 significant digits."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([c["name"] for c in columns])
    for row in rows:
        writer.writerow([v if isinstance(v, str) else f"{float(v):.17g}" for v in row])
    return buf.getvalue().encode("utf-8")


def write_fixture(directory, name, *, columns, rows, parameters, oracle, case, description, convergence=None, notes=()):
    """Write ``<directory>/<name>.csv`` and ``<name>.json``; return both paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = csv_bytes(columns, rows)
    sidecar = {
        "schema": SIDECAR_SCHEMA,
        "version": SIDECAR_VERSION,
        "case": case,
        "description": description,
        "oracle": oracle,
        "parameters": parameters,
        "columns": columns,
        "generator": {
            "name": "pi_oracles",
            "version": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "date": dt.date.today().isoformat(),
        "input_hash": canonical_hash(parameters),
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "convergence": convergence or {},
        "notes": list(notes),
    }
    csv_path = directory / f"{name}.csv"
    json_path = directory / f"{name}.json"
    csv_path.write_bytes(data)
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def read_fixture(csv_path):
    """Return ``(header, array, sidecar)`` for a fixture written by :func:`write_fixture`."""
    csv_path = Path(csv_path)
    sidecar = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        values = np.array([[float(v) for v in row] for row in reader])
    return header, values, sidecar
