"""Test canonical MATPOWER v2 input-only projection and check remaining MATPOWER cases vs PGLib."""

from __future__ import annotations

import os
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
HOLDOUT = V9 / "holdout_non_pglib"
CASES_RAW = HOLDOUT / "cases"
CASES_CANON = HOLDOUT / "cases_canonical_input"
PGLIB_DIR = ROOT / "build/round9/rc/cases"
MATPOWER_COMMIT = "a3a6d8241ef594244c93c14ea49e825c171c2e1b"

EXTRA_MATPOWER = [
    "case18.m",
    "case22.m",
    "case24_ieee_rts.m",
    "case5.m",
    "case11kundur.m",
    "case89pegase.m",
    "case1354pegase.m",
    "case1888rte.m",
    "case1951rte.m",
    "case2848rte.m",
    "case2868rte.m",
    "case2869pegase.m",
    "case6468rte.m",
    "case6470rte.m",
    "case6495rte.m",
    "case6515rte.m",
    "case8387pegase.m",
    "case9241pegase.m",
    "case13659pegase.m",
]


def download(name: str) -> bytes:
    dest = CASES_RAW / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    url = f"https://raw.githubusercontent.com/MATPOWER/matpower/{MATPOWER_COMMIT}/data/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "antigravity-holdout-verifier"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return data


def project_canonical_matpower_v2(raw_path: Path, out_path: Path) -> tuple[bool, str]:
    """Strip ONLY non-electrical metadata cell arrays and post-solve output columns (bus>13, gen>21, branch>13).

    Refuses if any unsupported electrical field (dcline, storage, switch, etc.) is present,
    or if any table contains non-numeric expressions (Inf, NaN, sqrt, MATLAB variables).
    """
    text = raw_path.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    fields = set(re.findall(r"^\s*mpc\.([A-Za-z0-9_]+)\s*=", cleaned, flags=re.M))
    allowed_all = {"version", "baseMVA", "bus", "gen", "branch", "gencost", "areas", "bus_name", "genfuel", "gentype"}
    extra_electrical = sorted(fields - allowed_all)
    if extra_electrical:
        return False, f"unsupported electrical fields: {extra_electrical}"
    for req in ("version", "baseMVA", "bus", "gen", "branch", "gencost"):
        if req not in fields:
            return False, f"missing required field: {req}"

    ver_m = re.search(r"mpc\.version\s*=\s*'([^']+)'\s*;", cleaned)
    if not ver_m or ver_m.group(1) != "2":
        return False, "version != '2'"
    base_m = re.search(r"mpc\.baseMVA\s*=\s*([^;\n]+);", cleaned)
    if not base_m:
        return False, "missing baseMVA"
    base_str = base_m.group(1).strip()
    try:
        float(base_str)
    except ValueError:
        return False, f"non-literal baseMVA: {base_str}"

    stem = out_path.stem
    lines = [
        f"function mpc = {stem}",
        f"% Canonical MATPOWER v2 input-only projection of {raw_path.name}",
        "% Stripped ONLY string metadata (bus_name/genfuel/gentype) and post-solve output cols.",
        "mpc.version = '2';",
        f"mpc.baseMVA = {base_str};",
    ]
    col_limits = {"bus": 13, "gen": 21, "branch": 13, "gencost": None}
    for key in ("bus", "gen", "branch", "gencost"):
        m = re.search(rf"mpc\.{key}\s*=\s*\[(.*?)\]\s*;", cleaned, flags=re.S)
        if not m:
            return False, f"missing matrix {key}"
        body = m.group(1)
        raw_rows = [r.strip() for r in re.split(r"[;\n]+", body) if r.strip()]
        lim = col_limits[key]
        out_rows = []
        for r in raw_rows:
            if not re.fullmatch(r"[\s0-9eE+.,\-]+", r):
                return False, f"non-numeric token in {key}: {r[:60]}"
            toks = [t for t in re.split(r"[\s,]+", r.strip()) if t]
            if lim is not None:
                if len(toks) < lim and not (key == "gen" and len(toks) == 10):
                    return False, f"{key} too narrow: {len(toks)}"
                toks = toks[:lim]
            out_rows.append("\t".join(toks) + ";")
        lines.append(f"mpc.{key} = [")
        lines.extend(out_rows)
        lines.append("];")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, "ok"


def main() -> None:
    CASES_CANON.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(V9 / "src_v9"))
    from native_opf import matcase

    # Index PGLib nominal + api + sad for deep electrical comparison
    corpus = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    pglib_by_shape: dict[tuple[int, int, int], list[tuple[str, object, object, object]]] = {}
    for entry in corpus["files"]:
        p = PGLIB_DIR / entry["path"]
        g, bnd, d, _ = matcase.convert(p.read_bytes())
        pglib_by_shape.setdefault((int(g.nb), int(g.ng), int(g.ne)), []).append((entry["path"], g, bnd, d))

    print("=== Extra MATPOWER/matpower/data verbatim check ===")
    for name in EXTRA_MATPOWER:
        raw = download(name)
        try:
            g, bnd, d, _ = matcase.convert(raw)
            shape = (int(g.nb), int(g.ng), int(g.ne))
            matches = pglib_by_shape.get(shape, [])
            diff_note = "NEW_SHAPE"
            if matches:
                # Check if parameters actually differ from every matching-shape PGLib file
                diffs = []
                for mp, mg, mbnd, md in matches:
                    if not (
                        np.allclose(d, md)
                        and np.allclose(g.c1, mg.c1)
                        and np.allclose(g.c2, mg.c2)
                        and np.allclose(g.rate_a, mg.rate_a)
                        and np.allclose(bnd, mbnd)
                    ):
                        diffs.append(mp)
                diff_note = f"same_shape({len(matches)}) ALL_DIFF={len(diffs)==len(matches)}"
            print(f"[VERB] {name:22s} | nb={g.nb:5d} ng={g.ng:4d} ne={g.ne:5d} rated={int(g.has_rate_mask.sum()):5d} | {diff_note}")
        except Exception as exc:
            print(f"[REJ ] {name:22s} | err={exc}")

    print("\n=== Canonical input-only projection check (post-solve cols + string metadata stripped) ===")
    candidates = [
        "case_ACTIVSg200.m",
        "case_ACTIVSg500.m",
        "case_ACTIVSg2000.m",
        "case_ACTIVSg10k.m",
        "case_ACTIVSg25k.m",
        "case_ACTIVSg70k.m",
        "case145.m",
        "case2736sp.m",
        "case2737sop.m",
        "case2746wp.m",
        "case2746wop.m",
        "case_ieee30.m",
        "case14.m",
        "case57.m",
        "case118.m",
        "pm_frankenstein_00.m",
    ]
    for name in candidates:
        raw_p = CASES_RAW / name
        out_p = CASES_CANON / (raw_p.stem + "_input.m")
        ok, msg = project_canonical_matpower_v2(raw_p, out_p)
        if not ok:
            print(f"[PROJ_REJ] {name:22s} | {msg}")
            continue
        try:
            g, bnd, d, _ = matcase.convert(out_p.read_bytes())
            shape = (int(g.nb), int(g.ng), int(g.ne))
            matches = pglib_by_shape.get(shape, [])
            diff_note = "NEW_SHAPE"
            if matches:
                diffs = []
                for mp, mg, mbnd, md in matches:
                    if not (
                        np.allclose(d, md)
                        and np.allclose(g.c1, mg.c1)
                        and np.allclose(g.c2, mg.c2)
                        and np.allclose(g.rate_a, mg.rate_a)
                        and np.allclose(bnd, mbnd)
                    ):
                        diffs.append(mp)
                diff_note = f"same_shape({len(matches)}) ALL_DIFF={len(diffs)==len(matches)}"
            print(
                f"[CANON_OK] {name:22s} | nb={g.nb:5d} ng={g.ng:5d} ne={g.ne:5d} "
                f"rated={int(g.has_rate_mask.sum()):5d} | {diff_note}"
            )
        except Exception as exc:
            print(f"[CONV_REJ] {name:22s} | {exc}")


if __name__ == "__main__":
    main()
