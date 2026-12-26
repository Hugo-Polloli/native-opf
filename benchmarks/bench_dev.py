"""Fast 13-case dev benchmark + external float64 KKT verifier harness (v8 vs v9)."""
import ctypes as ct
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
CASES_DIR = ROOT / "build/round9/rc/cases"
R4 = ROOT / "build/round4"

sys.path[:0] = [str(R4 / p) for p in ("astra", "audit_astra", "audit_neon")]


def load_external_verifiers(paths_map):
    """Load the two independent float64 verifiers from build/round4 (read-only)."""
    import types

    def replace(text, old, new):
        assert text.count(old) == 1, old
        return text.replace(old, new)

    def load_mod(name, path, text):
        m = types.ModuleType(name)
        m.__file__ = str(path)
        sys.modules[name] = m
        exec(compile(text, str(path), "exec"), vars(m))
        return m

    # Note: match FIELD.md's isolated-bus shunt fix and true MATPOWER unbounded non-slack va
    # (in-memory only, zero edits outside v9_moonshot/).
    f1 = R4 / "audit_astra/source_audit.py"
    src1 = f1.read_text()
    src1 = replace(
        src1,
        "    require(\n        np.isin(b[:, 1], [1, 2, 3]).all()",
        "    inactive = b[:, 1] == 4\n    require(not np.any(b[inactive, 2:4]), 'isolated injection')\n    require(not np.isin(e[e[:,10]==1,:2],b[inactive,0]).any() and not np.isin(g[g[:,7]==1,0],b[inactive,0]).any(),'isolated device')\n    b=b[~inactive]\n    require(\n        np.isin(b[:, 1], [1, 2, 3]).all()",
    )
    src1 = replace(src1, "bus|gen|branch|gencost", "bus|gen|branch|gencost|areas")
    src1 = replace(src1, "    va = np.full(n, np.pi)", "    va = np.full(n, np.inf)")
    src1 = replace(
        src1,
        "def _fb(s, y):\n"
        "    # Stable even when one positive argument dwarfs the other.\n"
        "    big = np.maximum(abs(s), abs(y))\n"
        "    small = np.minimum(abs(s), abs(y))\n"
        "    correction = small * (small / np.where(big == 0, 1.0, np.hypot(s, y) + big))\n"
        "    remainder = np.where(abs(s) >= abs(y), y + 2 * np.minimum(s, 0.0), s + 2 * np.minimum(y, 0.0))\n"
        "    return _max(abs(remainder - correction))",
        "def _fb(s, y):\n"
        "    s = np.asarray(s, dtype=float)\n"
        "    y = np.asarray(y, dtype=float)\n"
        "    fin = np.isfinite(s)\n"
        "    out = np.where(fin, 0.0, abs(y))\n"
        "    if np.any(fin):\n"
        "        sf, yf = s[fin], y[fin]\n"
        "        big = np.maximum(abs(sf), abs(yf))\n"
        "        small = np.minimum(abs(sf), abs(yf))\n"
        "        correction = small * (small / np.where(big == 0, 1.0, np.hypot(sf, yf) + big))\n"
        "        remainder = np.where(abs(sf) >= abs(yf), yf + 2 * np.minimum(sf, 0.0), sf + 2 * np.minimum(yf, 0.0))\n"
        "        out[fin] = abs(remainder - correction)\n"
        "    return _max(out)",
    )
    src1 = replace(
        src1,
        "                angle_err,\n                _max(abs(x[a.n : 2 * a.n]) - np.pi),\n            )",
        "                angle_err,\n            )",
    )
    a = load_mod("ext_source_audit", f1, src1)
    a.PINS = {p.name: spec for p, spec in paths_map.items()}

    f2 = R4 / "audit_neon/verifier.py"
    b = load_mod(
        "ext_verifier",
        f2,
        replace(f2.read_text(), '"branch", "gencost"}', '"branch", "gencost", "areas"}'),
    )
    return a, b


def load_solver_pkg(name, pkg_root, build_dir):
    os.environ["OPF_BUILD"] = str(build_dir)
    pkg = Path(pkg_root) / "native_opf"
    spec = importlib.util.spec_from_file_location(
        name, pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    solver = importlib.import_module(name + ".solver")
    solver._library()
    matcase = importlib.import_module(name + ".matcase")
    return solver, matcase


DEV_CASES = [
    ("pglib_opf_case118_ieee", 1.0),
    ("pglib_opf_case300_ieee", 1.0),
    ("pglib_opf_case1888_rte__sad", 1.0),
    ("pglib_opf_case1888_rte__sad", 1.03),
    ("pglib_opf_case2848_rte", 1.0),
    ("pglib_opf_case6495_rte__sad", 1.0),
    ("pglib_opf_case8387_pegase", 1.0),
    ("pglib_opf_case10192_epigrids", 1.0),
    ("pglib_opf_case10192_epigrids__api", 1.0),
    ("pglib_opf_case13659_pegase", 1.0),
    ("pglib_opf_case24464_goc__sad", 1.0),
    ("pglib_opf_case30000_goc", 1.0),
    ("pglib_opf_case78484_epigrids", 1.0),
]


def run_dev(compare_v8=True, threads=None, verify_ext=True):
    manifest = json.loads((V9 / "baseline_v8/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}

    paths_map = {by_stem[stem][0]: by_stem[stem][1] for stem, _ in DEV_CASES}
    ext_a, ext_b = load_external_verifiers(paths_map) if verify_ext else (None, None)

    v8_solver, v8_mat = load_solver_pkg("v8_pkg", V9 / "baseline_v8", V9 / "baseline_v8/build")
    if threads is not None:
        os.environ["OPF_THREADS"] = str(threads)
    v9_solver, v9_mat = load_solver_pkg("v9_pkg", V9 / "src_v9", V9 / "src_v9/build")

    print(f"{'Case':34s} | {'v8_ms':>8s} {'v8_path':>18s} | {'v9_ms':>8s} {'v9_path':>18s} | {'Spdup':>6s} | {'dCost%':>8s} | {'v9_kkt':>8s} {'ext':>4s}")
    print("-" * 128)

    tot_v8 = 0.0
    tot_v9 = 0.0
    ratios = []
    passed = 0

    for stem, scale in DEV_CASES:
        p, spec = by_stem[stem]
        raw = p.read_bytes()
        g8, b8, d8, _ = v8_mat.convert(raw)
        g9, b9, d9, _ = v9_mat.convert(raw)
        dem8 = d8 * scale
        dem9 = d9 * scale

        t0 = perf_counter()
        p8, a8, tr8 = v8_solver.Solver(g8, b8).solve(dem8)
        ms8 = (perf_counter() - t0) * 1000
        path8 = "+".join(h["method"] + str(h["it"]) for h in tr8)

        t1 = perf_counter()
        p9, a9, tr9 = v9_solver.Solver(g9, b9).solve(dem9)
        ms9 = (perf_counter() - t1) * 1000
        path9 = "+".join(h["method"] + str(h["it"]) for h in tr9)

        ext_ok = "SKIP"
        if p9 is not None and verify_ext:
            grid_a = ext_a.load(p)
            peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
            vals = [p9.x, p9.lam_g, p9.lam_x, p9.angle]
            ra = ext_a.verify(grid_a, scale, *vals, g9.cost_scale, demand=dem9, cost=a9["cost"])
            rb = ext_b.verify_dispatch(
                peer_b,
                x=p9.x,
                lam_g=p9.lam_g,
                lam_x=p9.lam_x,
                angle=p9.angle,
                load_scale=scale,
                demand=dem9,
                mapping=ext_b.MappingSpec(va_box_pi=False, cost_scale=g9.cost_scale),
                reported_cost=a9["cost"],
            )
            ext_ok = "PASS" if (ra["ok"] and rb["ok"]) else f"FAIL"
            if not (ra["ok"] and rb["ok"]):
                print(f"  EXT FAIL on {stem}: a={ra} b={rb}")
        elif p9 is None:
            ext_ok = "NONE"

        if p9 is not None and (not verify_ext or ext_ok == "PASS"):
            passed += 1

        spdup = ms8 / ms9 if ms9 > 0 else 0.0
        dcost = 100.0 * (a9["cost"] - a8["cost"]) / abs(a8["cost"]) if (p8 is not None and p9 is not None) else float("nan")
        kkt9 = a9.get("kkt", float("nan")) if p9 is not None else float("nan")

        tot_v8 += ms8
        tot_v9 += ms9
        if p8 is not None and p9 is not None:
            ratios.append(spdup)

        label = f"{stem}@{scale:g}" if scale != 1.0 else stem
        print(f"{label:34s} | {ms8:8.1f} {path8:>18s} | {ms9:8.1f} {path9:>18s} | {spdup:5.2f}x | {dcost:+7.4f}% | {kkt9:8.2e} {ext_ok:>4s}")

    geomean = float(np.exp(np.mean(np.log(ratios)))) if ratios else 0.0
    print("-" * 128)
    print(f"Passed: {passed}/{len(DEV_CASES)} | Total v8={tot_v8:.1f}ms vs v9={tot_v9:.1f}ms ({tot_v8/tot_v9:.2f}x wall) | Geomean speedup={geomean:.2f}x | Median={np.median(ratios):.2f}x")


if __name__ == "__main__":
    th = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_dev(threads=th)
