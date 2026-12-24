"""Regenerate the hand-calculation fixtures: ``cd tests && uv run python -m pi_handcalc [--no-bundle] [case ...]``."""

import argparse

from .ac_cases import AC_CASES
from .compare_cases import COMPARE_CASES, U4_CASES, VIP_CASES
from .dc_cases import DC_CASES
from .edge_cases import EDGE_CASES
from .fixtures import COMPARE_DIR, write_case


def main():
    parser = argparse.ArgumentParser(prog="pi_handcalc", description="Regenerate the hand-calculation fixtures.")
    parser.add_argument("cases", nargs="*", metavar="case", help="cases to write (default: all)")
    parser.add_argument("--no-bundle", action="store_true", help="keep the committed bundles")
    args = parser.parse_args()
    bundle, wanted = not args.no_bundle, set(args.cases)
    for kind, makers in (("dc", DC_CASES), ("ac", AC_CASES)):
        for make in makers:
            case = make()
            if not wanted or case.name in wanted:
                print(write_case(case, kind, bundle))
    for make in COMPARE_CASES + EDGE_CASES + VIP_CASES + U4_CASES:
        case = make()
        if not wanted or case.name in wanted:
            print(write_case(case, "ac", bundle, COMPARE_DIR))


if __name__ == "__main__":
    main()
