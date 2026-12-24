"""Independent Python consumer for the shared contract vectors."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]


def load_json(path: Path) -> object:
    """Load one JSON document."""
    return json.loads(path.read_text(encoding="utf-8"))


def vector_models() -> list[str]:
    """Models that have shared conformance vectors."""
    return sorted({p.name.split(".")[0] for p in (ROOT / "fixtures").glob("*.valid.json")})


def registry() -> Registry:
    """Every generated schema by its $id; schemas reference each other."""
    resources = []
    for path in sorted((ROOT / "generated" / "schema").glob("*.json")):
        schema = load_json(path)
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def check(model: str) -> None:
    """Accept every valid vector and reject every invalid one for ``model``."""
    schema = load_json(ROOT / "generated" / "schema" / f"{model}.json")
    validator = Draft202012Validator(schema, registry=registry(), format_checker=FormatChecker())
    fixtures = ROOT / "fixtures"
    for path in sorted(fixtures.glob(f"{model}.valid.*json")):
        if list(validator.iter_errors(load_json(path))):
            raise SystemExit(f"{path.name}: valid vector did not conform")
    for path in sorted(fixtures.glob(f"{model}.invalid.*json")):
        if not list(validator.iter_errors(load_json(path))):
            raise SystemExit(f"{path.name}: invalid vector unexpectedly conformed")


def check_oracle_fixtures() -> None:
    """Every oracle sidecar the repository ships conforms to OracleFixture."""
    schema = load_json(ROOT / "generated" / "schema" / "OracleFixture.json")
    validator = Draft202012Validator(schema, registry=registry(), format_checker=FormatChecker())
    sidecars = sorted((ROOT.parent / "fixtures" / "oracles").rglob("*.json"))
    for path in sidecars:
        if list(validator.iter_errors(load_json(path))):
            raise SystemExit(f"{path}: oracle sidecar does not conform")


def main() -> None:
    """Validate every model's shared accepted and rejected payloads."""
    models = vector_models()
    if not models:
        raise SystemExit("no conformance vectors found")
    for model in models:
        check(model)
    check_oracle_fixtures()


if __name__ == "__main__":
    main()
