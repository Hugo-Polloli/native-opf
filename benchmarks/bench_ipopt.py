"""Head-to-head benchmark: Compiled Rust-IPOPT (MUMPS+METIS) vs baseline_v8 vs v9 (1T & 8T).
Uses the exact compiled build/round4/astra/bin/ipopt_acopf.dll (read-only) with IPOPT tol=3e-6
and bound_relax_factor=0.0, verified by BOTH external float64 KKT verifiers.
Run with: uv run --offline --with casadi --with numpy --with scipy python -B bench_ipopt.py
"""
import csv
import ctypes as ct
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
CASES_DIR = ROOT / "build/round9/rc/cases"
IPOPT_WRAPPER_DLL = ROOT / "build/round4/astra/bin/ipopt_acopf.dll"

sys.path.insert(0, str(V9))
from bench_dev import DEV_CASES, load_external_verifiers, load_solver_pkg


def load_ipopt_libs():
    import casadi as ca
    d = Path(ca.__file__).resolve().parent
    ipopt_dll = d / "libipopt-3.dll"
    assert ipopt_dll.exists(), f"Missing {ipopt_dll}"
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(d))
    ct.CDLL(str(ipopt_dll))
    lib = ct.CDLL(str(IPOPT_WRAPPER_DLL))
    ptr, size = ct.c_void_p, ct.c_size_t
    mat2 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    ends_t = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    vec1 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.create_ipopt.argtypes = [ct.c_char_p, size, size, size, ends_t, mat2, mat2, mat2]
    lib.create_ipopt.restype = ptr
    lib.destroy_ipopt.argtypes = [ptr]
    lib.destroy_ipopt.restype = None
    lib.set_str_option.argtypes = [ptr, ct.c_char_p, ct.c_char_p]
    lib.set_str_option.restype = ct.c_int32
    lib.set_num_option.argtypes = [ptr, ct.c_char_p, ct.c_double]
    lib.set_num_option.restype = ct.c_int32
    lib.set_int_option.argtypes = [ptr, ct.c_char_p, ct.c_int32]
    lib.set_int_option.restype = ct.c_int32
    lib.solve_ipopt.argtypes = [
        ptr, vec1, vec1, vec1, vec1, vec1, vec1,
        ct.POINTER(ct.c_int32), ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint32),
    ]
    lib.solve_ipopt.restype = ct.c_int32
    return lib, ipopt_dll


def solve_ipopt_case(lib, ipopt_dll, grid, bounds, demand, tol=3e-6, max_iter=500):
    t0 = perf_counter()
    nb, ne, ng = int(grid.nb), int(grid.ne), int(grid.ng)
    rated = np.asarray(grid.has_rate_mask, dtype=bool)
    n_rated = int(rated.sum())
    n_var = 2 * nb + 2 * ng
    m_con = 2 * nb + 2 * n_rated + ne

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
    cs = float(grid.cost_scale)
    gens = np.ascontiguousarray(
        np.column_stack((
            grid.gen_bus_idx, grid.pg_min, grid.pg_max, grid.qg_min, grid.qg_max,
            grid.c2 / cs, grid.c1 / cs, grid.c0 / cs,
        )),
        dtype=np.float64,
    )
    ptr = lib.create_ipopt(str(ipopt_dll).encode("utf-8"), nb, ne, ng, ends, buses, lines, gens)
    assert ptr, "create_ipopt failed"
    try:
        lib.set_num_option(ptr, b"tol", tol)
        lib.set_num_option(ptr, b"constr_viol_tol", 1e-6)
        lib.set_num_option(ptr, b"dual_inf_tol", 3e-6)
        lib.set_num_option(ptr, b"compl_inf_tol", 1e-11)
        lib.set_num_option(ptr, b"acceptable_tol", 3e-5)
        lib.set_num_option(ptr, b"bound_relax_factor", 0.0)
        lib.set_num_option(ptr, b"mumps_pivtol", 1e-4)
        lib.set_num_option(ptr, b"max_wall_time", 60.0)
        lib.set_int_option(ptr, b"max_iter", 350)
        lib.set_str_option(ptr, b"linear_system_scaling", b"none")
        lib.set_str_option(ptr, b"linear_solver", b"mumps")
        lib.set_str_option(ptr, b"mu_strategy", b"monotone" if nb >= 2000 else b"adaptive")

        lbx = np.concatenate((buses[:, 2], buses[:, 4], grid.pg_min, grid.qg_min))
        ubx = np.concatenate((buses[:, 3], buses[:, 5], grid.pg_max, grid.qg_max))
        x = np.ascontiguousarray(np.clip(0.5 * (lbx + ubx), lbx, ubx), dtype=np.float64)
        x[nb : 2 * nb] = 0.0
        lam_g = np.zeros(m_con, dtype=np.float64)
        z_l = np.zeros(n_var, dtype=np.float64)
        z_u = np.zeros(n_var, dtype=np.float64)
        pd = np.ascontiguousarray(demand[:nb], dtype=np.float64)
        qd = np.ascontiguousarray(demand[nb:], dtype=np.float64)
        iters = ct.c_int32(0)
        cb_ms = ct.c_double(0.0)
        evals = ct.c_uint32(0)
        status = int(lib.solve_ipopt(ptr, pd, qd, x, lam_g, z_l, z_u, ct.byref(iters), ct.byref(cb_ms), ct.byref(evals)))
    finally:
        lib.destroy_ipopt(ptr)
    wall_ms = (perf_counter() - t0) * 1000.0
    lam_x = z_u - z_l
    angle_dual = lam_g[-ne:].copy()
    lam_g_main = lam_g[:-ne].copy()
    pg = x[2 * nb : 2 * nb + ng]
    cost = float(np.sum(grid.c2 * pg * pg + grid.c1 * pg + grid.c0))
    return dict(status=status, iters=int(iters.value), ms=wall_ms, x=x, lam_g=lam_g_main, lam_x=lam_x, angle=angle_dual, cost=cost)


def main(output=V9 / "results_v9_vs_ipopt.csv"):
    manifest = json.loads((V9 / "baseline_v8/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[stem][0]: by_stem[stem][1] for stem, _ in DEV_CASES}
    ext_a, ext_b = load_external_verifiers(paths_map)

    lib_ip, ipopt_dll = load_ipopt_libs()
    v8_solver, v8_mat = load_solver_pkg("v8_pkg", V9 / "baseline_v8", V9 / "baseline_v8/build")
    os.environ["OPF_THREADS"] = "1"
    v9_solver, v9_mat = load_solver_pkg("v9_pkg", V9 / "src_v9", V9 / "src_v9/build")

    rows = []
    print(f"{'Case':34s} | {'IPOPT_ms':>9s} {'it':>3s} | {'v8_ms':>8s} | {'v9_1T':>7s} {'vsIP':>6s} | {'v9_8T':>7s} {'vsIP':>6s} {'vsV8':>5s} | {'dC_IP%':>8s} | {'ext':>7s}", flush=True)
    print("-" * 124, flush=True)

    for stem, scale in DEV_CASES:
        p, spec = by_stem[stem]
        raw = p.read_bytes()
        g8, b8, d8, _ = v8_mat.convert(raw)
        g9, b9, d9, _ = v9_mat.convert(raw)
        dem8, dem9 = d8 * scale, d9 * scale

        # Run IPOPT MUMPS (compiled Rust callbacks, tol=3e-6)
        ip = solve_ipopt_case(lib_ip, ipopt_dll, g9, b9, dem9, tol=3e-6, max_iter=500)

        t0 = perf_counter()
        p8, a8, tr8 = v8_solver.Solver(g8, b8).solve(dem8)
        ms8 = (perf_counter() - t0) * 1000

        os.environ["OPF_THREADS"] = "1"
        t1 = perf_counter()
        p1, a1, tr1 = v9_solver.Solver(g9, b9).solve(dem9)
        ms1 = (perf_counter() - t1) * 1000

        os.environ["OPF_THREADS"] = "8"
        t2 = perf_counter()
        p9, a9, tr9 = v9_solver.Solver(g9, b9).solve(dem9)
        ms9 = (perf_counter() - t2) * 1000

        grid_a = ext_a.load(p)
        peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
        ip_ok = False
        if ip["status"] in (0, 1):
            ra = ext_a.verify(grid_a, scale, ip["x"], ip["lam_g"], ip["lam_x"], ip["angle"], g9.cost_scale, demand=dem9, cost=ip["cost"])
            rb = ext_b.verify_dispatch(peer_b, x=ip["x"], lam_g=ip["lam_g"], lam_x=ip["lam_x"], angle=ip["angle"], load_scale=scale, demand=dem9, reported_cost=ip["cost"])
            ip_ok = bool(ra["ok"] and rb["ok"])
        def verified(point, audit, grid, demand):
            if point is None:
                return False
            ra = ext_a.verify(grid_a, scale, point.x, point.lam_g, point.lam_x, point.angle,
                              grid.cost_scale, demand=demand, cost=audit["cost"])
            rb = ext_b.verify_dispatch(peer_b, x=point.x, lam_g=point.lam_g, lam_x=point.lam_x,
                                       angle=point.angle, load_scale=scale, demand=demand,
                                       reported_cost=audit["cost"])
            return bool(ra["ok"] and rb["ok"])

        v8_ok = verified(p8, a8, g8, dem8)
        v1_ok = verified(p1, a1, g9, dem9)
        v9_ok = verified(p9, a9, g9, dem9)
        dc_ip = 100.0 * (a9["cost"] - ip["cost"]) / abs(ip["cost"]) if (ip_ok and v9_ok) else float("nan")
        sp1_ip = ip["ms"] / ms1 if ip_ok and v1_ok else float("nan")
        sp8_ip = ip["ms"] / ms9 if ip_ok and v9_ok else float("nan")
        sp8_v8 = ms8 / ms9 if v8_ok and v9_ok else float("nan")
        label = f"{stem}@{scale:g}" if scale != 1.0 else stem
        print(f"{label:34s} | {ip['ms']:9.1f} {ip['iters']:3d} | {ms8:8.1f} | {ms1:7.1f} {sp1_ip:5.1f}x | {ms9:7.1f} {sp8_ip:5.1f}x {sp8_v8:4.2f}x | {dc_ip:+7.4f}% | {'IP' if ip_ok else 'ip'}/{'V9' if v9_ok else 'v9'}", flush=True)
        rows.append(dict(
            case=label, nb=g9.nb, ipopt_status=ip["status"], ipopt_ok=int(ip_ok), ipopt_ms=round(ip["ms"], 2), ipopt_it=ip["iters"], ipopt_cost=ip["cost"] if ip_ok else "",
            v8_ok=int(v8_ok), v8_ms=round(ms8, 2), v8_cost=a8["cost"] if p8 else "",
            v9_1t_ok=int(v1_ok), v9_1t_ms=round(ms1, 2), v9_8t_ms=round(ms9, 2), v9_ok=int(v9_ok), v9_cost=a9["cost"] if p9 else "",
            spdup_1t_vs_ipopt=round(sp1_ip, 2) if np.isfinite(sp1_ip) else "",
            spdup_8t_vs_ipopt=round(sp8_ip, 2) if np.isfinite(sp8_ip) else "",
            spdup_8t_vs_v8=round(sp8_v8, 2),
            dcost_vs_ipopt_pct=round(dc_ip, 6) if np.isfinite(dc_ip) else "",
        ))

    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    valid = [r for r in rows if r["ipopt_ok"] and r["v8_ok"] and r["v9_1t_ok"] and r["v9_ok"]]
    if not valid:
        print("No common verified cases.")
        return
    gm1 = float(np.exp(np.mean(np.log([r["spdup_1t_vs_ipopt"] for r in valid]))))
    gm8 = float(np.exp(np.mean(np.log([r["spdup_8t_vs_ipopt"] for r in valid]))))
    tot_ip = sum(r["ipopt_ms"] for r in valid)
    tot_v8 = sum(r["v8_ms"] for r in valid)
    tot_1t = sum(r["v9_1t_ms"] for r in valid)
    tot_8t = sum(r["v9_8t_ms"] for r in valid)
    print("-" * 124)
    print(f"Matched IPOPT+v9 ({len(valid)}/{len(rows)}): Total IPOPT={tot_ip/1000:.2f}s | v8={tot_v8/1000:.2f}s ({tot_ip/tot_v8:.1f}x) | v9-1T={tot_1t/1000:.2f}s ({tot_ip/tot_1t:.1f}x wall, {gm1:.1f}x gm) | v9-8T={tot_8t/1000:.2f}s ({tot_ip/tot_8t:.1f}x wall, {gm8:.1f}x gm)")


if __name__ == "__main__":
    main()
