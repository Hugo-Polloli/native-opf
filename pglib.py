# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""One cold solve per pinned PGLib input. Local files only, no MATLAB or network."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from native_opf import Solver, convert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local PGLib-OPF v23.07 directory")
    parser.add_argument("output", type=Path, help="New CSV path")
    parser.add_argument("--case", help="Optional exact case name without .m")
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Multiply both active and reactive demand",
    )
    args = parser.parse_args()
    if not 0 < args.scale < float("inf"):
        parser.error("Expected a finite positive scale")
    manifest = json.loads(Path(__file__).with_name("corpus.json").read_bytes())
    cases = [
        r
        for r in manifest["files"]
        if not args.case or Path(r["path"]).stem == args.case
    ]
    if not cases:
        parser.error("Unknown case")
    passed = 0
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("case scale ok cost kkt pf ineq ms attempts".split())
        for spec in cases:
            path = args.checkout / spec["path"]
            raw = path.read_bytes()
            if (
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
                != spec["sha"]
            ):
                raise ValueError(
                    f"{path} differs from the pinned input. Check revision and line endings."
                )
            grid, bounds, demand, _ = convert(raw)
            demand *= args.scale
            before = perf_counter()
            p, a, t = Solver(grid, bounds).solve(demand)
            elapsed = 1000 * (perf_counter() - before)
            ok = p is not None
            passed += int(ok)
            writer.writerow(
                [
                    path.stem,
                    args.scale,
                    int(ok),
                    a.get("cost") if ok else None,
                    a.get("kkt"),
                    a.get("pf"),
                    a.get("ineq"),
                    round(elapsed, 4),
                    "+".join(row["method"] + str(row["it"]) for row in t),
                ]
            )
            out.flush()
            print(path.stem, a.get("cost") if ok else "no accepted point", flush=True)
    print(f"{passed}/{len(cases)} accepted")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
