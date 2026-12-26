"""Unseen-network 5-arm benchmark: v9-1T, v9-8T, v8, IPOPT (MUMPS+METIS), MadNLP (MUMPS).

Uses the exact 14 disjoint-identity PGLib v23.07 grids from runs/native/v8/AUDIT_2026-12-25.md
(0 network-identity overlap with the 4 historical panels) at fresh load scales 0.97 and 1.02,
with warm starts initialized from each solver's own 0.95 seed.

Protocol:
- Two full execution orders (repeat 0 forward/rotated, repeat 1 exact reverse).
- Every arm is verified by BOTH independent external float64 KKT verifiers
  (build/round4/audit_astra/source_audit.py and build/round4/audit_neon/verifier.py)
  plus internal audit.verify before counting acceptance or speedups.
- No HSL MA27/MA57 is installed locally (Julia HSL_jll contains dummy stubs only);
  both IPOPT and MadNLP use MUMPS+METIS explicitly.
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
CASES_DIR = ROOT / "build/round9/rc/cases"
COORD = ROOT / "build/round3_rust/coordinator"
IPOPT_WRAPPER_DLL = ROOT / "build/round9/ipopt_acopf.dll"

sys.path.insert(0, str(V9))
from bench_dev import load_external_verifiers, load_solver_pkg

AUDIT_14 = [
    "pglib_opf_case30_as",
    "pglib_opf_case57_ieee__api",
    "pglib_opf_case118_ieee__sad",
    "pglib_opf_case200_activ",
    "pglib_opf_case500_goc__api",
    "pglib_opf_case2000_goc",
    "pglib_opf_case2746wp_k__sad",
    "pglib_opf_case2868_rte__api",
    "pglib_opf_case3120sp_k",
    "pglib_opf_case4661_sdet__sad",
    "pglib_opf_case6470_rte",
    "pglib_opf_case9591_goc__api",
    "pglib_opf_case10480_goc__sad",
    "pglib_opf_case13659_pegase",
]

EXTRA_UNEXPOSED = [
    "pglib_opf_case2746wop_k",
    "pglib_opf_case6515_rte",
    "pglib_opf_case10000_goc",
    "pglib_opf_case19402_goc",
]


def load_julia_ipopt_libs():
    """Load Julia-artifact IPOPT 3.14.20 (MUMPS+METIS) + LP64 OpenBLAS + Rust callback DLL."""
    art = COORD / "depot/artifacts"
    dirs = [COORD / "julia-1.12.7/bin", *art.glob("*/bin")]
    cookies = []
    if hasattr(os, "add_dll_directory"):
        for d in dirs:
            if d.is_dir():
                cookies.append(os.add_dll_directory(str(d)))
    blas = ct.CDLL(str(COORD / "julia-1.12.7/bin/libblastrampoline-5.dll"))
    openblas_path = next(art.glob("*/bin/libopenblas.dll"))
    ct.CDLL(str(openblas_path))
    assert blas.lbt_forward(os.fsencode(openblas_path), 1, 0, None) > 0
    ipopt_dll = next(art.glob("*/bin/libipopt-3.dll"))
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
    return lib, ipopt_dll, cookies


def solve_ipopt(lib, ipopt_dll, grid, bounds, demand, start_fn, audit_fn, point_cls, anchor=None):
    """Protocol matching AUDIT_2026-12-25.md: plan + start + IPOPT MUMPS + internal verify."""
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
        lib.set_num_option(ptr, b"mumps_pivtol", 1e-4)
        lib.set_num_option(ptr, b"max_wall_time", 45.0)
        lib.set_int_option(ptr, b"max_iter", 350)
        lib.set_str_option(ptr, b"linear_system_scaling", b"none")
        lib.set_str_option(ptr, b"linear_solver", b"mumps")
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
    return (pt if audit["ok"] else None), audit, dict(wall_ms=wall_ms, native_ms=native_ms, iters=int(iters.value), status=str(status))


def branch_flows(g, p):
    n = g.nb
    v = p.x[:n] * np.exp(1j * p.x[n : 2 * n])
    a, b = v[g.f_idx], v[g.t_idx]
    yff = g.Gff + 1j * g.Bff
    yft = g.Gft + 1j * g.Bft
    ytf = g.Gtf + 1j * g.Btf
    ytt = g.Gtt + 1j * g.Btt
    return np.array([a * (yff * a + yft * b).conj(), b * (ytf * a + ytt * b).conj()])


class MadNLPWorker:
    """Isolated Julia 1.12.7 + ExaModelsPower 0.4.8 + MadNLP 0.12.1 (MUMPS) worker."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log = (workdir / "julia.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            JULIA_DEPOT_PATH=str(COORD / "depot"),
            JULIA_NUM_THREADS="1",
            JULIA_IMAGE_THREADS="1",
            JULIA_NUM_GC_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="-1",
        )
        self.p = subprocess.Popen(
            [
                str(COORD / "julia-1.12.7/bin/julia.exe"),
                "--startup-file=no",
                "--compiled-modules=existing",
                "--project=" + str(ROOT / "native_opf/bench"),
                str(ROOT / "native_opf/bench/worker.jl"),
            ],
            cwd=str(workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=env,
        )
        self.info = self._wait("READY")
        assert self.info.startswith("READY 1.12.7"), self.info

    def _wait(self, prefix):
        for line in self.p.stdout:
            if line.startswith(prefix):
                return line.strip()
            if line.startswith("FAILED"):
                raise RuntimeError(f"Julia worker failed; see {self.workdir / 'julia.log'}")
            print(line, file=self.log)
        raise RuntimeError("Julia worker exited unexpectedly")

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait()
        self.log.close()

    def solve(self, g, bounds, d, start_fn, audit_fn, point_cls, anchor=None):
        t0 = perf_counter()
        n, m, k = int(g.nb), int(g.ng), int(g.ne)
        p0 = anchor if anchor is not None else start_fn(g, d)
        s = branch_flows(g, p0).flatten()
        f, t = g.f_idx, g.t_idx
        vmax = g.vm_max

        def mag(tag):
            return np.hypot(getattr(g, "G" + tag), getattr(g, "B" + tag))

        big = 1.0 + np.maximum(
            vmax[f] * (mag("ff") * vmax[f] + mag("ft") * vmax[t]),
            vmax[t] * (mag("tt") * vmax[t] + mag("tf") * vmax[f]),
        )
        mask = g.has_rate_mask
        rate = np.where(mask, g.rate_a, big)
        y = np.zeros(1 + 7 * k + 2 * n, dtype=np.float64)
        if anchor is not None:
            y = anchor.full_y
        with (self.workdir / "input.bin").open("wb") as file:
            np.array([n, m, k, int(g.slack_idx.item()) + 1], dtype=np.int64).tofile(file)
            for data in [
                np.c_[d[:n], d[n:], g.gs_pu, g.bs_pu, g.vm_min, g.vm_max],
                np.c_[g.gen_bus_idx + 1, g.pg_min, g.pg_max, g.qg_min, g.qg_max, g.c2, g.c1, g.c0],
                np.c_[f + 1, t + 1, g.Gff, g.Bff, g.Gft, g.Bft, g.Gtt, g.Btt, g.Gtf, g.Btf, rate, bounds],
                np.r_[p0.x[n : 2 * n], p0.x[:n], p0.x[2 * n :], s.real, s.imag],
                y,
            ]:
                np.ascontiguousarray(data, dtype="<f8").tofile(file)
        self.p.stdin.write(f"mumps {int(anchor is not None)}\n")
        self.p.stdin.flush()
        parts = self._wait("DONE").split()
        _, backend, status, it_s, obj_s, pf_s, dual_s, setup_s, sym_s, solve_s, _ = parts
        assert "mumps" in backend.lower(), backend

        l = 2 * (n + m)
        a = np.fromfile(self.workdir / "output.bin", dtype="<f8")
        x, lam, z = np.split(a, [l + 4 * k, l + 4 * k + len(y)])

        def perm(u):
            return np.r_[u[n : 2 * n], u[:n], u[2 * n : l]]

        u = lam / g.cost_scale
        thermal = u[-2 * k :].reshape(2, k)
        q = point_cls(
            perm(x),
            np.r_[-u[1 + 5 * k : 1 + 5 * k + 2 * n], thermal[:, mask].flatten()],
            perm(z) / g.cost_scale,
        )
        q.full_y = lam.copy()
        q.angle = u[1 + 4 * k : 1 + 5 * k].copy()
        flow_err = float(np.max(np.abs(branch_flows(g, q).flatten() - (x[l : l + 2 * k] + 1j * x[l + 2 * k :]))))
        sent_price = float(np.max(np.abs(thermal[:, ~mask]), initial=0.0))
        audit = audit_fn(g, q, d, bounds, q.angle)
        obj = float(obj_s)
        if audit["ok"] and (
            not np.isfinite(obj)
            or abs(audit["cost"] - obj) > 1e-5
            or not np.isfinite(flow_err)
            or flow_err >= 1e-5
            or not np.isfinite(sent_price)
            or sent_price >= 1e-5
        ):
            audit.update(ok=False, error="auxiliary mismatch")
        wall_ms = (perf_counter() - t0) * 1000.0
        native_ms = float(solve_s)
        return (q if audit["ok"] else None), audit, dict(wall_ms=wall_ms, native_ms=native_ms, iters=int(it_s), status=status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 2 small cases only to verify harness")
    parser.add_argument("--extra", action="store_true", help="Run the 4 extra unexposed large grids")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.smoke:
        case_list = ["pglib_opf_case30_as", "pglib_opf_case118_ieee__sad"]
        out_csv = args.output or (V9 / "results_v9_unseen_smoke.csv")
    elif args.extra:
        case_list = EXTRA_UNEXPOSED
        out_csv = args.output or (V9 / "results_v9_unseen_extra.csv")
    else:
        case_list = AUDIT_14
        out_csv = args.output or (V9 / "results_v9_unseen_14.csv")

    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
    )

    manifest = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in case_list}
    ext_a, ext_b = load_external_verifiers(paths_map)
    # Allow the fresh unseen audit scales (0.95, 0.97, 1.02) in-memory without modifying build/round4/.
    def _loads_fresh(a, scale):
        ext_a.require(scale in (0.95, 0.97, 0.98, 1.0, 1.015, 1.02, 1.03), "unexpected load scale")
        return a.b[:, 2:4].T.ravel() / a.base * scale
    ext_a.loads = _loads_fresh

    v8_solver, v8_mat = load_solver_pkg("v8_pkg", V9 / "baseline_v8", V9 / "baseline_v8/build")
    os.environ["OPF_THREADS"] = "1"
    v9_solver, v9_mat = load_solver_pkg("v9_pkg", V9 / "src_v9", V9 / "src_v9/build")
    v9_audit = sys.modules["v9_pkg.audit"]
    v9_start = sys.modules["v9_pkg.start"]

    lib_ip, ipopt_dll, _cookies = load_julia_ipopt_libs()
    mad_dir = V9 / "tmp_madnlp"
    mad = MadNLPWorker(mad_dir)
    print(f"MadNLP worker: {mad.info}", flush=True)

    # Warm up MadNLP JIT on case3_lmbd cold + warm (excluded from benchmark)
    w_raw = (CASES_DIR / "pglib_opf_case3_lmbd.m").read_bytes()
    wg, wb, wd, _ = v9_mat.convert(w_raw)
    wp0, _, _ = mad.solve(wg, wb, wd * 0.95, v9_start._transformer_start, v9_audit.verify, v9_start.Point, None)
    assert wp0 is not None, "MadNLP warmup cold failed"
    wp1, _, _ = mad.solve(wg, wb, wd * 1.0, v9_start._transformer_start, v9_audit.verify, v9_start.Point, wp0)
    assert wp1 is not None, "MadNLP warmup warm failed"
    print("MadNLP JIT warmup complete (case3_lmbd cold + warm).", flush=True)

    ARMS = ["v9_1t", "v9_8t", "v8", "ipopt", "madnlp_mumps"]
    fieldnames = [
        "case", "nb", "ng", "ne", "scale", "mode", "repeat", "arm",
        "ok", "ext_ok", "wall_ms", "native_ms", "iters", "status",
        "cost", "kkt", "pf", "ineq",
    ]

    def dual_ext_verify(grid_a, peer_b, g, dem, scale, pt, audit):
        if pt is None or not audit.get("ok"):
            return False, float("nan"), float("nan"), float("nan")
        ra = ext_a.verify(grid_a, scale, pt.x, pt.lam_g, pt.lam_x, pt.angle, g.cost_scale, demand=dem, cost=audit["cost"])
        rb = ext_b.verify_dispatch(peer_b, x=pt.x, lam_g=pt.lam_g, lam_x=pt.lam_x, angle=pt.angle, load_scale=scale, demand=dem, reported_cost=audit["cost"])
        ok = bool(ra["ok"] and rb["ok"])
        return ok, float(audit["kkt"]), float(audit["pf"]), float(audit["ineq"])

    def run_arm(arm, g8, b8, g9, b9, dem, anchor):
        if arm == "v8":
            t0 = perf_counter()
            pt, au, tr = v8_solver.Solver(g8, b8, anchor, d_seed8 if anchor else None).solve(dem)
            wall_ms = (perf_counter() - t0) * 1000.0
            nat_ms = sum(h["solve_ms"] for h in tr)
            iters = sum(h["it"] for h in tr)
            status = "+".join(h["method"] + str(h["it"]) for h in tr)
            return pt, au, wall_ms, nat_ms, iters, status
        if arm in ("v9_1t", "v9_8t"):
            os.environ["OPF_THREADS"] = "1" if arm == "v9_1t" else "8"
            t0 = perf_counter()
            pt, au, tr = v9_solver.Solver(g9, b9, anchor, d_seed9 if anchor else None).solve(dem)
            wall_ms = (perf_counter() - t0) * 1000.0
            nat_ms = sum(h["solve_ms"] for h in tr)
            iters = sum(h["it"] for h in tr)
            status = "+".join(h["method"] + str(h["it"]) for h in tr)
            return pt, au, wall_ms, nat_ms, iters, status
        if arm == "ipopt":
            pt, au, info = solve_ipopt(lib_ip, ipopt_dll, g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor)
            return pt, au, info["wall_ms"], info["native_ms"], info["iters"], info["status"]
        if arm == "madnlp_mumps":
            pt, au, info = mad.solve(g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor)
            return pt, au, info["wall_ms"], info["native_ms"], info["iters"], info["status"]
        raise ValueError(arm)

    all_rows = []
    try:
        with out_csv.open("w", newline="", encoding="utf-8") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            fout.flush()

            for ci, stem in enumerate(case_list):
                p, spec = by_stem[stem]
                raw = p.read_bytes()
                g8, b8, d8, _ = v8_mat.convert(raw)
                g9, b9, d9, _ = v9_mat.convert(raw)
                d_seed8 = d8 * 0.95
                d_seed9 = d9 * 0.95
                grid_a = ext_a.load(p)
                peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])

                # 1. Own 0.95 seed per arm
                seeds = {}
                seed_order = ARMS[ci % len(ARMS) :] + ARMS[: ci % len(ARMS)]
                for arm in seed_order:
                    dem = d_seed8 if arm == "v8" else d_seed9
                    pt, au, wms, nms, it, st = run_arm(arm, g8, b8, g9, b9, dem, None)
                    ext_ok, kkt, pf, ineq = dual_ext_verify(grid_a, peer_b, g8 if arm == "v8" else g9, dem, 0.95, pt, au)
                    ok = int(pt is not None and au.get("ok", False) and ext_ok)
                    seeds[arm] = pt if ok else None
                    row = dict(
                        case=stem, nb=g9.nb, ng=g9.ng, ne=g9.ne, scale=0.95, mode="seed", repeat=0, arm=arm,
                        ok=ok, ext_ok=int(ext_ok), wall_ms=round(wms, 4), native_ms=round(nms, 4),
                        iters=it, status=st, cost=au["cost"] if ok else "",
                        kkt=kkt if ok else "", pf=pf if ok else "", ineq=ineq if ok else "",
                    )
                    writer.writerow(row)
                    all_rows.append(row)
                fout.flush()
                print(
                    f"[{ci+1:2d}/{len(case_list)}] {stem:30s} nb={g9.nb:5d} seeds: "
                    + " ".join(f"{a}={'OK' if seeds[a] is not None else 'NO'}" for a in ARMS),
                    flush=True,
                )

                # 2. Fresh scales 0.97 & 1.02, cold & warm, 2 reversed orders
                for rep in (0, 1):
                    for si, scale in enumerate((0.97, 1.02)):
                        for mi, mode in enumerate(("cold", "warm")):
                            shift = (ci + 2 * si + mi) % len(ARMS)
                            order = ARMS[shift:] + ARMS[:shift]
                            if rep == 1:
                                order = list(reversed(order))
                            line_parts = []
                            for arm in order:
                                dem = (d8 if arm == "v8" else d9) * scale
                                anchor = seeds[arm] if mode == "warm" else None
                                if mode == "warm" and anchor is None:
                                    # Seed unavailable -> fall back to cold (same as protocol)
                                    anchor = None
                                pt, au, wms, nms, it, st = run_arm(arm, g8, b8, g9, b9, dem, anchor)
                                ext_ok, kkt, pf, ineq = dual_ext_verify(grid_a, peer_b, g8 if arm == "v8" else g9, dem, scale, pt, au)
                                ok = int(pt is not None and au.get("ok", False) and ext_ok)
                                row = dict(
                                    case=stem, nb=g9.nb, ng=g9.ng, ne=g9.ne, scale=scale, mode=mode, repeat=rep, arm=arm,
                                    ok=ok, ext_ok=int(ext_ok), wall_ms=round(wms, 4), native_ms=round(nms, 4),
                                    iters=it, status=st, cost=au["cost"] if ok else "",
                                    kkt=kkt if ok else "", pf=pf if ok else "", ineq=ineq if ok else "",
                                )
                                writer.writerow(row)
                                all_rows.append(row)
                                line_parts.append(f"{arm}:{wms:.1f}ms({'OK' if ok else 'NO'})")
                            fout.flush()
                            print(f"    rep{rep} @{scale:4.2f} {mode:4s} | " + " | ".join(line_parts), flush=True)
    finally:
        mad.close()
        for f in ("input.bin", "output.bin"):
            fp = mad_dir / f
            if fp.exists():
                fp.unlink()

    # Print crisp verified summary
    print("\n=== SUMMARY (DUAL EXT-VERIFIED ONLY) ===")
    for arm in ARMS:
        s_rows = [r for r in all_rows if r["arm"] == arm and r["mode"] == "seed"]
        c_rows = [r for r in all_rows if r["arm"] == arm and r["mode"] == "cold"]
        w_rows = [r for r in all_rows if r["arm"] == arm and r["mode"] == "warm"]
        print(
            f"  {arm:12s}: seeds={sum(r['ok'] for r in s_rows)}/{len(s_rows)} | "
            f"cold={sum(r['ok'] for r in c_rows)}/{len(c_rows)} | "
            f"warm={sum(r['ok'] for r in w_rows)}/{len(w_rows)}"
        )

    for v9_arm in ("v9_1t", "v9_8t"):
        for ref in ("v8", "ipopt", "madnlp_mumps"):
            for mode in ("cold", "warm"):
                ratios = []
                dcs = []
                by_key = {}
                for r in all_rows:
                    if r["mode"] == mode and r["arm"] in (v9_arm, ref):
                        by_key.setdefault((r["case"], r["scale"], r["repeat"]), {})[r["arm"]] = r
                for pair in by_key.values():
                    if v9_arm in pair and ref in pair and pair[v9_arm]["ok"] and pair[ref]["ok"]:
                        ratios.append(pair[ref]["wall_ms"] / pair[v9_arm]["wall_ms"])
                        c0, c1 = float(pair[ref]["cost"]), float(pair[v9_arm]["cost"])
                        dcs.append(100.0 * (c1 - c0) / abs(c0))
                if ratios:
                    med = float(np.median(ratios))
                    gm = float(np.exp(np.mean(np.log(ratios))))
                    wins = sum(1 for x in ratios if x >= 1.0)
                    print(
                        f"  {v9_arm:5s} vs {ref:12s} ({mode:4s}, n={len(ratios):2d}): "
                        f"med={med:5.2f}x gm={gm:5.2f}x wins={wins}/{len(ratios)} "
                        f"max_dC={max(dcs):+.5f}% min_dC={min(dcs):+.5f}%"
                    )


if __name__ == "__main__":
    main()
