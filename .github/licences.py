"""Writes the licences of every crate linked into the released binaries.

    python3 .github/licences.py TARGET BIN... > THIRD-PARTY-LICENCES.txt

MIT, BSD and Apache ask for their notices to go with a binary. The crates are
those `cargo metadata` resolves for TARGET from the packages BIN, without
build and test dependencies. Equal texts are written once.
"""

import json
import subprocess
import sys
from pathlib import Path

NAMES = ("licen", "copying", "notice", "unlicense", "copyright")


def linked(metadata: dict, names: list[str]) -> list[dict]:
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    members = set(metadata["workspace_members"])
    left = [key for key in members if packages[key]["name"] in names]
    seen: set[str] = set()
    while left:
        key = left.pop()
        if key in seen:
            continue
        seen.add(key)
        for dep in nodes[key]["deps"]:
            if any(kind["kind"] is None for kind in dep["dep_kinds"]):
                left.append(dep["pkg"])
    return sorted((packages[key] for key in seen - members), key=lambda p: (p["name"], p["version"]))


def texts(package: dict) -> list[str]:
    """The licence files beside the crate, or above it in its repository."""
    folder = Path(package["manifest_path"]).parent
    for place in (folder, *folder.parents[:3]):
        found = sorted(p for p in place.iterdir() if p.is_file() and p.name.lower().startswith(NAMES))
        if found:
            return [p.read_text(encoding="utf-8", errors="replace").strip() for p in found]
        if (place / ".git").exists() or (place / ".cargo-ok").exists():
            break
    return []


def main(target: str, *names: str) -> None:
    command = ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target]
    metadata = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    crates = linked(metadata, list(names))
    users: dict[str, list[str]] = {}
    without = []
    print("Crates linked into these binaries, with their licences and notices.\n")
    for crate in crates:
        name = f"{crate['name']} {crate['version']}"
        if not crate["license"] and not crate["license_file"]:
            sys.exit(f"{name} states no licence")
        print(f"{name}  {crate['license'] or 'see its file'}  {crate['repository'] or ''}".rstrip())
        found = texts(crate)
        if not found:
            without.append(f"{name}: {crate['license']}, {', '.join(crate['authors']) or 'its authors'}")
        for text in found:
            users.setdefault(text, []).append(name)
    if without:
        print("\nThese ship no licence file; the licence they state applies:\n")
        print("\n".join(without))
    for text, names_ in sorted(users.items(), key=lambda item: item[1]):
        print(f"\n{'=' * 78}\n{', '.join(names_)}\n{'=' * 78}\n\n{text}")


if __name__ == "__main__":
    main(*sys.argv[1:])
