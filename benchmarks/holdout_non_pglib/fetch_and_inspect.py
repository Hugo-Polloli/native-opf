"""Fetch genuine non-PGLib MATPOWER .m grids from official public repos and inspect them."""

from __future__ import annotations

import os
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
HOLDOUT = V9 / "holdout_non_pglib"
CASES_OUT = HOLDOUT / "cases"
PGLIB_DIR = ROOT / "build/round9/rc/cases"

MATPOWER_COMMIT = "a3a6d8241ef594244c93c14ea49e825c171c2e1b"
PM_COMMIT = "a4dc99638e39855bf5bad8b220a6ad665862f366"

MATPOWER_FILES = [
    # Texas A&M ACTIVSg synthetic grids
    "case_ACTIVSg200.m",
    "case_ACTIVSg500.m",
    "case_ACTIVSg2000.m",
    "case_ACTIVSg10k.m",
    "case_ACTIVSg25k.m",
    "case_ACTIVSg70k.m",
    "case_SyntheticUSA.m",
    # Non-PGLib MATPOWER transmission / distribution / benchmark grids
    "case1197.m",
    "case533mt_hi.m",
    "case533mt_lo.m",
    "case145.m",
    "case141.m",
    "case136ma.m",
    "case118zh.m",
    "case94pi.m",
    "case85.m",
    "case69.m",
    "case60nordic.m",
    "case59.m",
    "case33bw.m",
    "case_RTS_GMLC.m",
    "case9.m",
    "case6ww.m",
    "case4gs.m",
    "case30pwl.m",
    "case30Q.m",
    # Raw MATPOWER Polish grids
    "case2383wp.m",
    "case2736sp.m",
    "case2737sop.m",
    "case2746wp.m",
    "case2746wop.m",
    "case3012wp.m",
    "case3120sp.m",
    "case3375wp.m",
    # Raw MATPOWER classic IEEE grids (distinct from PGLib modified versions)
    "case_ieee30.m",
    "case30.m",
    "case14.m",
    "case39.m",
    "case57.m",
    "case118.m",
    "case300.m",
]

PM_FILES = [
    ("pm_case6.m", "case6.m"),
    ("pm_case7_tplgy.m", "case7_tplgy.m"),
    ("pm_case9.m", "case9.m"),
    ("pm_case24.m", "case24.m"),
    ("pm_frankenstein_00.m", "frankenstein_00.m"),
]


def download(url: str, dest: Path) -> bytes:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "antigravity-holdout-verifier"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return data


def quick_mpc_fields(raw: bytes) -> list[str]:
    text = raw.decode("utf-8-sig", errors="replace")
    cleaned = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    return sorted(set(re.findall(r"^\s*mpc\.([A-Za-z0-9_]+)\s*=", cleaned, flags=re.M)))


def main() -> None:
    CASES_OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(V9 / "src_v9"))
    from native_opf import matcase

    # Load all 198 PGLib v23.07 SHA-256 digests and (nb, ng, ne) signatures
    corpus = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    pglib_sha256: dict[str, str] = {}
    pglib_shapes: dict[tuple[int, int, int], list[str]] = {}
    for entry in corpus["files"]:
        p = PGLIB_DIR / entry["path"]
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        pglib_sha256[h] = entry["path"]
        g, _, _, _ = matcase.convert(raw)
        pglib_shapes.setdefault((int(g.nb), int(g.ng), int(g.ne)), []).append(entry["path"])

    print(f"Indexed {len(pglib_sha256)} PGLib v23.07 files ({len(pglib_shapes)} distinct (nb,ng,ne) tuples).\n")

    manifest = []
    sources = [
        (
            "MATPOWER",
            name,
            f"https://raw.githubusercontent.com/MATPOWER/matpower/{MATPOWER_COMMIT}/data/{name}",
        )
        for name in MATPOWER_FILES
    ] + [
        (
            "PowerModels.jl",
            local_name,
            f"https://raw.githubusercontent.com/lanl-ansi/PowerModels.jl/{PM_COMMIT}/test/data/matpower/{remote_name}",
        )
        for local_name, remote_name in PM_FILES
    ]

    for repo, local_name, url in sources:
        dest = CASES_OUT / local_name
        try:
            raw = download(url, dest)
        except Exception as exc:
            print(f"[FETCH ERR] {local_name:24s} ({repo}): {exc}")
            manifest.append({"repo": repo, "file": local_name, "url": url, "fetch_error": str(exc)})
            continue

        h256 = hashlib.sha256(raw).hexdigest()
        fields = quick_mpc_fields(raw)
        sha_match = pglib_sha256.get(h256)
        rec = {
            "repo": repo,
            "file": local_name,
            "url": url,
            "size_bytes": len(raw),
            "sha256": h256,
            "pglib_sha_match": sha_match,
            "mpc_fields": fields,
        }
        try:
            g, bnd, d, _ = matcase.convert(raw)
            shape = (int(g.nb), int(g.ng), int(g.ne))
            same_shape = pglib_shapes.get(shape, [])
            rec.update(
                {
                    "convert_ok": True,
                    "nb": int(g.nb),
                    "ng": int(g.ng),
                    "ne": int(g.ne),
                    "n_rated": int(g.has_rate_mask.sum()),
                    "pglib_same_shape": same_shape,
                }
            )
            tag = "OK"
            shape_note = f"same_shape={len(same_shape)}" if same_shape else "NEW_SHAPE"
            print(
                f"[{tag:4s}] {local_name:24s} | {len(raw):9d}B | nb={g.nb:5d} ng={g.ng:4d} ne={g.ne:5d} "
                f"rated={int(g.has_rate_mask.sum()):5d} | {shape_note:12s} | sha_pglib={sha_match}"
            )
        except Exception as exc:
            rec.update({"convert_ok": False, "convert_error": str(exc)})
            print(
                f"[REJ ] {local_name:24s} | {len(raw):9d}B | err={exc} | fields={fields}"
            )
        manifest.append(rec)

    (HOLDOUT / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ok_cnt = sum(1 for r in manifest if r.get("convert_ok"))
    rej_cnt = sum(1 for r in manifest if r.get("convert_ok") is False)
    print(f"\nSummary: {len(manifest)} fetched, {ok_cnt} accepted verbatim by matcase.convert, {rej_cnt} rejected.")


if __name__ == "__main__":
    main()
