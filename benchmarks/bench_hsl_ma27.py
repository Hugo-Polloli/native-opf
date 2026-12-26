"""Head-to-head HSL MA27 benchmark: v9-1T & v9-8T vs IPOPT+HSL MA27 and MadNLP+HSL MA27.

Uses separately licensed (non-commercial) Coin-HSL Archive v2023.11.17 binaries unpacked locally in
v9_moonshot/tmp_hsl/ (benchmark only; never packaged or redistributed).

Runs BOTH:
  - Flagship 6 large grids (6495_rte .. 78484_epigrids) at nominal 1.0, cold, 2 reversed orders
  - Unseen 14 disjoint grids (AUDIT_14) at fresh 0.97 & 1.02, cold & warm from own 0.95 seed, 2 reversed orders

Every accepted solution is verified by BOTH independent external float64 KKT verifiers.
"""
import argparse
import csv
import ctypes as ct
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
SOTA_JL = V9 / "sota_julia"
HSL_BIN = V9 / "tmp_hsl/CoinHSL-archive.v2023.11.17.x86_64-w64-mingw32-libgfortran5/bin"
HSL_DLL = HSL_BIN / "libhsl.dll"
CASES_DIR = ROOT / "build/round9/rc/cases"
COORD = ROOT / "build/round3_rust/coordinator"

sys.path.insert(0, str(V9))
from bench_dev import load_external_verifiers, load_solver_pkg
import bench_unseen_14 as bu
from bench_sota import AUDIT_14, FLAGSHIP_6, SotaJuliaWorker


def load_ipopt_with_hsl():
    """Load IPOPT 3.14.20 + Rust callbacks with Coin-HSL bin directory on DLL search path."""
    cookies = []
    if hasattr(os, "add_dll_directory"):
        cookies.append(os.add_dll_directory(str(HSL_BIN)))
    os.environ["PATH"] = str(HSL_BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["JULIA_HSL_LIBRARY_PATH"] = str(HSL_BIN)
    # Ensure libhsl_subset.dll exists next to libhsl.dll in tmp_hsl for HSL.jl
    subset_dll = HSL_BIN / "libhsl_subset.dll"
    if not subset_dll.exists() and HSL_DLL.exists():
        import shutil
        shutil.copy2(HSL_DLL, subset_dll)
    lib, ipopt_dll, base_cookies = bu.load_julia_ipopt_libs()
    return lib, ipopt_dll, cookies + base_cookies


def solve_ipopt_ma27(lib, ipopt_dll, grid, bounds, demand, start_fn, audit_fn, point_cls, anchor=None, max_wall=60.0, max_iter=350, scaling="none"):
    t0 = perf_counter()
    nb, ne, ng = int(grid.nb), int(grid.ne), int(grid.ng)
    rated = np.asarray(grid.has_rate_mask, dtype=bool)
    n_rated = int(rated.sum())
    n_var = 2 * nb + 2 * ng
    m_con = 2 * nb + 2 * n_rated + ne
    warm = anchor is not None

    ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
    angle = np.where(np.asarray(grid.non_slack_mask, dtype=bool), math.pi, 0.0)
    buses = np.ascontiguousarray(
        np.column_stack((grid.gs_pu, grid.bs_pu, grid.vm_min, grid.vm_max, -angle, angle)),
        dtype=np.float64,
    )
    lines = np.ascontiguousarray(
        np.column_stack((
            grid.Gff, grid.Bff, grid.Gft, grid.Bft,
            grid.Gtt, grid.Btt, grid.Gtf, grid.Btf,
            np.where(rated, grid.rate_a_sq, np.inf),
            bounds,
        )),
        dtype=np.float64,
    )
    pg_min = np.asarray(grid.pg_min, dtype=np.float64)
    pg_max = np.where(np.asarray(grid.free_pg_mask, dtype=bool), grid.pg_max, pg_min)
    qg_min = np.asarray(grid.qg_min, dtype=np.float64)
    qg_max = np.where(np.asarray(grid.free_qg_mask, dtype=bool), grid.qg_max, qg_min)
    cs = float(grid.cost_scale)
    gens = np.ascontiguousarray(
        np.column_stack((
            grid.gen_bus_idx, pg_min, pg_max, qg_min, qg_max,
            grid.c2 / cs, grid.c1 / cs, grid.c0 / cs,
        )),
        dtype=np.float64,
    )
    lbx = np.concatenate((buses[:, 2], buses[:, 4], pg_min, qg_min))
    ubx = np.concatenate((buses[:, 3], buses[:, 5], pg_max, qg_max))

    ptr = lib.create_ipopt(str(ipopt_dll).encode("utf-8"), nb, ne, ng, ends, buses, lines, gens)
    assert ptr, "create_ipopt failed"
    try:
        lib.set_num_option(ptr, b"tol", 1e-6)
        lib.set_num_option(ptr, b"constr_viol_tol", 1e-6)
        lib.set_num_option(ptr, b"dual_inf_tol", 1e-6)
        lib.set_num_option(ptr, b"compl_inf_tol", 1e-11)
        lib.set_num_option(ptr, b"acceptable_tol", 1e-5)
        lib.set_num_option(ptr, b"bound_relax_factor", 0.0)
        lib.set_num_option(ptr, b"max_wall_time", float(max_wall))
        lib.set_int_option(ptr, b"max_iter", int(max_iter))
        lib.set_str_option(ptr, b"linear_system_scaling", scaling.encode("utf-8"))
        lib.set_str_option(ptr, b"hsllib", str(HSL_DLL).encode("utf-8"))
        lib.set_str_option(ptr, b"linear_solver", b"ma27")
        lib.set_str_option(ptr, b"mu_strategy", b"monotone" if (not warm and nb >= 2000) else b"adaptive")
        if warm:
            lib.set_str_option(ptr, b"warm_start_init_point", b"yes")
            lib.set_num_option(ptr, b"warm_start_bound_push", 1e-6)
            lib.set_num_option(ptr, b"warm_start_mult_bound_push", 1e-6)
            lib.set_num_option(ptr, b"warm_start_bound_frac", 1e-6)
            lib.set_num_option(ptr, b"warm_start_slack_bound_frac", 1e-6)
            lib.set_num_option(ptr, b"warm_start_slack_bound_push", 1e-6)

        if warm:
            x = np.ascontiguousarray(np.clip(anchor.x, lbx, ubx), dtype=np.float64)
            lam_g = np.ascontiguousarray(np.r_[anchor.lam_g, anchor.angle], dtype=np.float64)
            z_l = np.ascontiguousarray(np.maximum(-anchor.lam_x, 0.0), dtype=np.float64)
            z_u = np.ascontiguousarray(np.maximum(anchor.lam_x, 0.0), dtype=np.float64)
        else:
            st = start_fn(grid, demand)
            x = np.ascontiguousarray(np.clip(st.x, lbx, ubx), dtype=np.float64)
            lam_g = np.zeros(m_con, dtype=np.float64)
            z_l = np.zeros(n_var, dtype=np.float64)
            z_u = np.zeros(n_var, dtype=np.float64)

        pd = np.ascontiguousarray(demand[:nb], dtype=np.float64)
        qd = np.ascontiguousarray(demand[nb:], dtype=np.float64)
        iters = ct.c_int32(0)
        cb_ms = ct.c_double(0.0)
        evals = ct.c_uint32(0)
        t_nat = perf_counter()
        status = int(lib.solve_ipopt(ptr, pd, qd, x, lam_g, z_l, z_u, ct.byref(iters), ct.byref(cb_ms), ct.byref(evals)))
        native_ms = (perf_counter() - t_nat) * 1000.0
    finally:
        lib.destroy_ipopt(ptr)

    pt = None
    audit = dict(ok=False, error="nonfinite")
    if np.isfinite(x).all() and np.isfinite(lam_g).all() and np.isfinite(z_l).all() and np.isfinite(z_u).all():
        pt = point_cls(x, lam_g[:-ne].copy(), z_u - z_l)
        pt.angle = lam_g[-ne:].copy()
        audit = audit_fn(grid, pt, demand, bounds, pt.angle)
    wall_ms = (perf_counter() - t0) * 1000.0
    return (pt if audit["ok"] else None), audit, dict(
        wall_ms=wall_ms, setup_ms=0.0, sym_ms=0.0, native_ms=native_ms,
        iters=int(iters.value), status=str(status), backend=f"IPOPT/HSL_MA27(sc={scaling})", vram_free_mb=-1.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "all"], default="smoke")
    parser.add_argument("--scaling", default="mc19")
    parser.add_argument("--with-madnlp", action="store_true", default=True)
    parser.add_argument("--output", type=Path, default=V9 / "results_v9_sota_hsl_ma27.csv")
    args = parser.parse_args()

    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    os.environ["PATH"] = str(HSL_BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["JULIA_HSL_LIBRARY_PATH"] = str(HSL_BIN)
    # Ensure libhsl_subset.dll exists next to libhsl.dll in tmp_hsl for HSL.jl
    subset_dll = HSL_BIN / "libhsl_subset.dll"
    if not subset_dll.exists() and HSL_DLL.exists():
        import shutil
        shutil.copy2(HSL_DLL, subset_dll)

    manifest = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    needed_stems = sorted(set(AUDIT_14 + FLAGSHIP_6))
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in needed_stems}
    ext_a, ext_b = load_external_verifiers(paths_map)

    def _loads_fresh(a, scale):
        ext_a.require(scale in (0.95, 0.97, 0.98, 1.0, 1.015, 1.02, 1.03), "unexpected load scale")
        return a.b[:, 2:4].T.ravel() / a.base * scale

    ext_a.loads = _loads_fresh

    os.environ["OPF_THREADS"] = "1"
    v9_solver, v9_mat = load_solver_pkg("v9_pkg", V9 / "src_v9", V9 / "src_v9/build")
    v9_audit = sys.modules["v9_pkg.audit"]
    v9_start = sys.modules["v9_pkg.start"]

    lib_ip, ipopt_dll, _cookies = load_ipopt_with_hsl()

    # Check if MadNLP + HSL MA27 loads cleanly in Julia
    jl = None
    madnlp_ma27_ok = False
    if args.with_madnlp:
        jl_dir = V9 / "tmp_sota_hsl_jl"
        jl = SotaJuliaWorker(jl_dir)
        print(f"Julia worker for HSL MA27: {jl.info}", flush=True)
        w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
        wg, wb, wd, _ = v9_mat.convert(w_raw)
        wp0, au0, info0 = jl.solve("ma27", wg, wb, wd * 0.95, v9_start._transformer_start, v9_audit.verify, v9_start.Point, None, tol=1e-9, max_iter=150, max_wall=45.0)
        wp1, au1, info1 = jl.solve("ma27", wg, wb, wd * 1.0, v9_start._transformer_start, v9_audit.verify, v9_start.Point, wp0, tol=1e-9, max_iter=150, max_wall=45.0)
        madnlp_ma27_ok = bool(au0.get("ok") and au1.get("ok"))
        print(f"  MadNLP+HSL MA27 warmup: cold={au0.get('ok')}({info0['native_ms']:.1f}ms) warm={au1.get('ok')}({info1['native_ms']:.1f}ms) backend={info1['backend']} status={info1['status']}", flush=True)
        if not madnlp_ma27_ok:
            jl.close()
            jl = None

    def dual_ext_verify(grid_a, peer_b, g, dem, scale, pt, audit):
        if pt is None or not audit.get("ok"):
            return False, float("nan"), float("nan"), float("nan")
        ra = ext_a.verify(grid_a, scale, pt.x, pt.lam_g, pt.lam_x, pt.angle, g.cost_scale, demand=dem, cost=audit["cost"])
        rb = ext_b.verify_dispatch(peer_b, x=pt.x, lam_g=pt.lam_g, lam_x=pt.lam_x, angle=pt.angle, load_scale=scale, demand=dem, reported_cost=audit["cost"])
        ok = bool(ra["ok"] and rb["ok"])
        return ok, float(audit["kkt"]), float(audit["pf"]), float(audit["ineq"])

    def run_arm(arm, g9, b9, dem, anchor, d_seed, max_iter=250, max_wall=60.0):
        if arm in ("v9_1t", "v9_8t"):
            os.environ["OPF_THREADS"] = "1" if arm == "v9_1t" else "8"
            t0 = perf_counter()
            pt, au, tr = v9_solver.Solver(g9, b9, anchor, d_seed if anchor else None).solve(dem)
            wall_ms = (perf_counter() - t0) * 1000.0
            nat_ms = sum(h["solve_ms"] for h in tr)
            iters = sum(h["it"] for h in tr)
            status = "+".join(h["method"] + str(h["it"]) for h in tr)
            return pt, au, dict(wall_ms=wall_ms, setup_ms=0.0, sym_ms=0.0, native_ms=nat_ms, iters=iters, status=status, backend=arm, vram_free_mb=-1.0)
        if arm == "ipopt_ma27":
            return solve_ipopt_ma27(lib_ip, ipopt_dll, g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor, max_wall=max_wall, max_iter=max(350, max_iter), scaling=args.scaling)
        if arm == "ipopt_ma27_mc19":
            return solve_ipopt_ma27(lib_ip, ipopt_dll, g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor, max_wall=max_wall, max_iter=max(350, max_iter), scaling="mc19")
        if arm == "madnlp_ma27":
            return jl.solve("ma27", g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor, tol=1e-9, max_iter=max_iter, max_wall=max_wall)
        raise ValueError(arm)

    if args.mode == "smoke":
        for stem in ["pglib_opf_case118_ieee__sad", "pglib_opf_case6495_rte", "pglib_opf_case13659_pegase"]:
            p, spec = by_stem[stem]
            g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
            grid_a = ext_a.load(p)
            peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
            print(f"\n=== HSL SMOKE {stem} (nb={g9.nb}) ===", flush=True)
            arms = ["v9_1t", "v9_8t", "ipopt_ma27", "ipopt_ma27_mc19"] + (["madnlp_ma27"] if madnlp_ma27_ok else [])
            for arm in arms:
                pt, au, info = run_arm(arm, g9, b9, d9, None, None, max_iter=250, max_wall=60.0)
                ext_ok, kkt, _, _ = dual_ext_verify(grid_a, peer_b, g9, d9, 1.0, pt, au)
                ok = int(pt is not None and au.get("ok", False) and ext_ok)
                print(f"  {arm:16s}: ok={ok} ext={int(ext_ok)} wall={info['wall_ms']:8.1f}ms solve={info['native_ms']:8.1f}ms it={info['iters']:3d} st={info['status']} cost={au.get('cost') if ok else ''} kkt={kkt if ok else ''}", flush=True)
        if jl is not None:
            jl.close()
        return

    arms = ["v9_1t", "v9_8t", "ipopt_ma27"] + (["madnlp_ma27"] if madnlp_ma27_ok else [])
    fieldnames = [
        "suite", "case", "nb", "ng", "ne", "scale", "mode", "repeat", "arm", "backend",
        "ok", "ext_ok", "wall_ms", "setup_ms", "sym_ms", "native_ms", "iters", "status",
        "vram_free_mb", "cost", "kkt", "pf", "ineq",
    ]
    try:
        with args.output.open("w", newline="", encoding="utf-8") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            fout.flush()

            def record(suite, stem, g9, scale, mode, rep, arm, pt, au, info, grid_a, peer_b, dem):
                ext_ok, kkt, pf, ineq = dual_ext_verify(grid_a, peer_b, g9, dem, scale, pt, au)
                ok = int(pt is not None and au.get("ok", False) and ext_ok)
                row = dict(
                    suite=suite, case=stem, nb=g9.nb, ng=g9.ng, ne=g9.ne, scale=scale, mode=mode, repeat=rep,
                    arm=arm, backend=info.get("backend", arm),
                    ok=ok, ext_ok=int(ext_ok),
                    wall_ms=round(info["wall_ms"], 4),
                    setup_ms=round(info.get("setup_ms", 0.0), 4),
                    sym_ms=round(info.get("sym_ms", 0.0), 4),
                    native_ms=round(info["native_ms"], 4),
                    iters=info["iters"], status=info["status"],
                    vram_free_mb=-1.0,
                    cost=au["cost"] if ok else "",
                    kkt=kkt if ok else "", pf=pf if ok else "", ineq=ineq if ok else "",
                )
                writer.writerow(row)
                return ok, row

            print("\n========== HSL MA27 FLAGSHIP 6 LARGE GRIDS (NOMINAL 1.0, 2 REVERSED ORDERS) ==========", flush=True)
            for ci, stem in enumerate(FLAGSHIP_6):
                p, spec = by_stem[stem]
                g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
                grid_a = ext_a.load(p)
                peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                mw = 120.0 if g9.nb >= 20000 else 60.0
                mi = 350 if g9.nb >= 20000 else 250
                for rep in (0, 1):
                    shift = ci % len(arms)
                    order = arms[shift:] + arms[:shift]
                    if rep == 1:
                        order = list(reversed(order))
                    print(f"[HSL Flagship {ci+1}/6] {stem} (nb={g9.nb}) rep={rep}", flush=True)
                    for arm in order:
                        pt, au, info = run_arm(arm, g9, b9, d9, None, None, max_iter=mi, max_wall=mw)
                        ok, row = record("flagship", stem, g9, 1.0, "cold", rep, arm, pt, au, info, grid_a, peer_b, d9)
                        print(f"    {arm:14s}: ok={ok} wall={row['wall_ms']:9.1f}ms sym={row['sym_ms']:7.1f}ms solve={row['native_ms']:9.1f}ms it={row['iters']:3d} st={row['status']}", flush=True)
                    fout.flush()

            print("\n========== HSL MA27 UNSEEN 14 DISJOINT GRIDS (0.97 & 1.02, COLD & WARM, 2 REVERSED ORDERS) ==========", flush=True)
            for ci, stem in enumerate(AUDIT_14):
                p, spec = by_stem[stem]
                g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
                d_seed = d9 * 0.95
                grid_a = ext_a.load(p)
                peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                seeds = {}
                seed_order = arms[ci % len(arms) :] + arms[: ci % len(arms)]
                for arm in seed_order:
                    pt, au, info = run_arm(arm, g9, b9, d_seed, None, None, max_iter=160, max_wall=45.0)
                    ok, _ = record("unseen14", stem, g9, 0.95, "seed", 0, arm, pt, au, info, grid_a, peer_b, d_seed)
                    seeds[arm] = pt if ok else None
                fout.flush()
                print(f"[{ci+1:2d}/14] {stem:30s} nb={g9.nb:5d} seeds: " + " ".join(f"{a}={'OK' if seeds[a] is not None else 'NO'}" for a in arms), flush=True)
                for rep in (0, 1):
                    for si, scale in enumerate((0.97, 1.02)):
                        for mi, mode in enumerate(("cold", "warm")):
                            shift = (ci + 2 * si + mi) % len(arms)
                            order = arms[shift:] + arms[:shift]
                            if rep == 1:
                                order = list(reversed(order))
                            parts = []
                            for arm in order:
                                dem = d9 * scale
                                anchor = seeds[arm] if mode == "warm" else None
                                pt, au, info = run_arm(arm, g9, b9, dem, anchor, d_seed, max_iter=160, max_wall=45.0)
                                ok, row = record("unseen14", stem, g9, scale, mode, rep, arm, pt, au, info, grid_a, peer_b, dem)
                                parts.append(f"{arm}:{row['wall_ms']:.1f}ms({'OK' if ok else 'NO'})")
                            fout.flush()
                            print(f"    rep{rep} @{scale:4.2f} {mode:4s} | " + " | ".join(parts), flush=True)
    finally:
        if jl is not None:
            jl.close()


if __name__ == "__main__":
    main()
