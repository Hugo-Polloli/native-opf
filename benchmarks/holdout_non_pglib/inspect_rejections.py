"""Inspect rejection causes in detail for MATPOWER non-PGLib files."""

from __future__ import annotations

import os
import re
from pathlib import Path

CASES = Path(os.environ["OPF_LAB_ROOT"]) / "v9_moonshot/holdout_non_pglib/cases"


def inspect_file(name: str) -> None:
    p = CASES / name
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    fields = re.findall(r"^\s*mpc\.([A-Za-z0-9_]+)\s*=\s*(.{0,40})", cleaned, flags=re.M)
    print(f"=== {name} ({p.stat().st_size:,} B) ===")
    for k, v in fields:
        print(f"  mpc.{k} = {v.strip()!r}")
    # Check matrix column counts & special tokens (Inf, NaN, etc.)
    for k in ("bus", "gen", "branch", "gencost"):
        m = re.search(rf"mpc\.{k}\s*=\s*\[(.*?)\]\s*;", cleaned, flags=re.S)
        if not m:
            continue
        body = m.group(1)
        rows = [r.strip() for r in re.split(r"[;\n]+", body) if r.strip()]
        widths = sorted({len(re.split(r"[\s,]+", r.strip())) for r in rows})
        bad = [r for r in rows if not re.fullmatch(r"[\s0-9eE+.,\-]+", r)]
        sample_bad = bad[:3]
        print(f"  table {k}: {len(rows)} rows, widths={widths}, non_numeric_rows={len(bad)} {sample_bad}")
        if k == "gencost" and not bad:
            models = sorted({int(float(re.split(r"[\s,]+", r)[0])) for r in rows})
            npts = sorted({int(float(re.split(r"[\s,]+", r)[3])) for r in rows})
            print(f"    gencost models={models}, n={npts}")
        if k == "bus" and not bad:
            btypes = {}
            for r in rows:
                bt = int(float(re.split(r"[\s,]+", r)[1]))
                btypes[bt] = btypes.get(bt, 0) + 1
            print(f"    bus types={btypes}")


for fn in [
    "case_ACTIVSg200.m",
    "case_ACTIVSg500.m",
    "case_ACTIVSg2000.m",
    "case_ACTIVSg10k.m",
    "case_ACTIVSg25k.m",
    "case_ACTIVSg70k.m",
    "case_SyntheticUSA.m",
    "case_RTS_GMLC.m",
    "case145.m",
    "case2383wp.m",
    "case2736sp.m",
    "case3012wp.m",
    "case3120sp.m",
    "case3375wp.m",
    "case533mt_hi.m",
    "case59.m",
]:
    inspect_file(fn)
