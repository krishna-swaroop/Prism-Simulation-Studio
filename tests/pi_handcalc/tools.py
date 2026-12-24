"""External tools the hand-calculation fixtures use: the bundle builder, kicad-cli and sim-worker.

Binaries come from the workspace's Cargo target directory (``CARGO_TARGET_DIR``
when set), built on demand with ``cargo build --release --locked``.
``kicad-cli`` is found from ``KICAD_CLI``, ``PATH`` or the usual macOS
application bundle.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MACOS_KICAD_CLI = Path("/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def target_dir() -> Path:
    env = os.environ.get("CARGO_TARGET_DIR")
    if env:
        return Path(env)
    meta = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return Path(json.loads(meta.stdout)["target_directory"])


def cargo_binary(package: str, name: str) -> Path:
    """Build ``package`` in release mode (a no-op when fresh) and return its binary ``name``."""
    subprocess.run(["cargo", "build", "--release", "--locked", "-q", "-p", package], cwd=ROOT, check=True)
    return target_dir() / "release" / name


def kicad_cli() -> Path | None:
    for candidate in (os.environ.get("KICAD_CLI"), shutil.which("kicad-cli"), str(MACOS_KICAD_CLI)):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def kicad_cli_version(cli: Path) -> str:
    return subprocess.run([str(cli), "version"], capture_output=True, text=True, check=True).stdout.strip()


def builder_version(builder: Path) -> dict:
    out = subprocess.run([str(builder), "version"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def build_bundle(builder: Path, project: Path, output: Path, cli: Path) -> str:
    """Run ``prism-bundle build`` with a ``kicad-cli`` zone refill; return its log."""
    done = subprocess.run(
        [str(builder), "build", str(project), "-o", str(output), "--kicad-cli", str(cli)],
        capture_output=True, text=True, check=True,
    )
    return done.stderr


ENGINES = {
    "dc-drop": "dc-drop-grid",
    "pi-ac": "ac-cell",
    "pdn-transient": "pdn-transient",
    "decoupling": "pi-decoupling",
}


def run_worker(
    worker: Path, bundle: Path, setup: dict, workspace: Path, analysis: str = "dc", cache: Path | None = None
) -> dict:
    """Stage ``bundle`` and ``setup`` as a job for ``analysis`` in ``workspace``, run sim-worker, return the result."""
    kind = next(a["kind"] for a in setup["analyses"] if a["id"] == analysis)
    inputs = workspace / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundle, inputs / "board.prism")
    (inputs / "setup.json").write_text(json.dumps(setup, indent=2), encoding="utf-8")
    job = {
        "schema": "prism.sim.job",
        "version": "a0",
        "job_id": setup["name"],
        "engine": {"id": ENGINES[kind]},
        "bundle": {"path": "input/board.prism", "sha256": sha256_file(inputs / "board.prism")},
        "setup": {"path": "input/setup.json", "sha256": sha256_file(inputs / "setup.json")},
        "analysis_id": analysis,
    }
    if cache is not None:
        job["mesh_cache_dir"] = str(cache)
    (workspace / "job.json").write_text(json.dumps(job), encoding="utf-8")
    done = subprocess.run([str(worker), "run", str(workspace / "job.json")], capture_output=True, text=True, check=False)
    result = json.loads((workspace / "out" / "result.json").read_text(encoding="utf-8"))
    result["_progress_tail"] = done.stdout.splitlines()[-3:]
    return result


def read_item_pack(path) -> dict:
    """Values of an item quantity pack (``prism.sim.quantity-pack`` a0) by item index.

    Layout: 8-byte magic, u32 header length, JSON header, zero padding to 8
    bytes, then the data block: ``count`` u32 indices at ``indices_offset``
    and ``count`` f32 values at ``values_offset``.
    """
    import struct
    import zlib

    raw = zlib.decompress(Path(path).read_bytes())
    (length,) = struct.unpack_from("<I", raw, 8)
    header = json.loads(raw[12 : 12 + length])
    data = 12 + length + (-(12 + length) % 8)
    items = header["items"]
    count = items["count"]
    indices = struct.unpack_from(f"<{count}I", raw, data + items["indices_offset"])
    values = struct.unpack_from(f"<{count}f", raw, data + items["values_offset"])
    return dict(zip(indices, values))
