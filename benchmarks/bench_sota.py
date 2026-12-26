"""Head-to-head SOTA AC-OPF benchmark on a 9800X3D + RTX 3070 8GB.

Benchmarks native-opf-v9 (1T & 8T) against every legally available local SOTA solver:
  - GPU SOTA: MadNLP 0.12.1 + ExaModelsPower 0.4.8 + NVIDIA cuDSS 1.0.0 (RTX 3070 8GB)
  - Commercial-grade CPU sparse direct: MadNLP 0.12.1 + Intel oneAPI MKL Pardiso (1T & 8T)
  - Open-source CPU baselines: IPOPT 3.14.20 (MUMPS+METIS, Rust callbacks) & MadNLP (MUMPS+METIS)

Suites:
  --smoke     : Quick verification on 3 cases (118__sad, 2000_goc, 6495_rte)
  --flagship  : 6 flagship large grids at nominal scale 1.0, cold, 2 reversed orders (all 7 arms)
  --unseen14  : Exact 14 unseen disjoint grids from AUDIT_2026-12-25.md at fresh scales 0.97 & 1.02,
                cold & warm from own 0.95 seed, 2 reversed orders (v9-1T, v9-8T, cuDSS, Pardiso 1T/8T)
  --all       : Both flagship + unseen14 written to results_v9_sota_2026-12-25.csv

Every accepted solution is verified by BOTH independent external float64 KKT verifiers
(build/round4/audit_astra/source_audit.py and build/round4/audit_neon/verifier.py)
plus internal audit.verify before counting acceptance or speedups.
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
CASES_DIR = ROOT / "build/round9/rc/cases"
COORD = ROOT / "build/round3_rust/coordinator"

sys.path.insert(0, str(V9))
from bench_dev import load_external_verifiers, load_solver_pkg
import bench_unseen_14 as bu

AUDIT_14 = bu.AUDIT_14

FLAGSHIP_6 = [
    "pglib_opf_case6495_rte",
    "pglib_opf_case13659_pegase",
    "pglib_opf_case20758_epigrids",
    "pglib_opf_case24464_goc__sad",
    "pglib_opf_case30000_goc",
    "pglib_opf_case78484_epigrids",
]


class SotaJuliaWorker:
    """Isolated Julia 1.12.7 worker inside v9_moonshot/sota_julia supporting cuDSS, PardisoMKL, MUMPS."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log = (workdir / "sota_julia.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            JULIA_DEPOT_PATH=f"{SOTA_JL / 'depot'};{COORD / 'depot'}",
            JULIA_NUM_THREADS="1",
            JULIA_IMAGE_THREADS="1",
            JULIA_NUM_GC_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        # Ensure GPU is visible for cuDSS!
        env.pop("CUDA_VISIBLE_DEVICES", None)
        self.p = subprocess.Popen(
            [
                str(COORD / "julia-1.12.7/bin/julia.exe"),
                "--startup-file=no",
                "--compiled-modules=existing",
                "--project=" + str(SOTA_JL),
                str(SOTA_JL / "sota_worker.jl"),
            ],
            cwd=str(workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=env,
        )
        self.info = self._wait_ready()

    def _wait_ready(self):
        for line in self.p.stdout:
            if line.startswith("READY "):
                return line.strip()
            print(line, file=self.log, end="")
        raise RuntimeError(f"SotaJuliaWorker failed to start; see {self.workdir / 'sota_julia.log'}")

    def _wait_done(self):
        for line in self.p.stdout:
            if line.startswith("DONE ") or line.startswith("ERR "):
                return line.strip()
            print(line, file=self.log, end="")
        raise RuntimeError(f"SotaJuliaWorker exited unexpectedly; see {self.workdir / 'sota_julia.log'}")

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("quit\n")
                self.p.stdin.flush()
                self.p.wait(timeout=15)
            except Exception:
                self.p.kill()
        self.log.close()

    def solve(self, jl_arm, g, bounds, d, start_fn, audit_fn, point_cls, anchor=None, tol=1e-9, max_iter=250, max_wall=60.0):
        t0 = perf_counter()
        n, m, k = int(g.nb), int(g.ng), int(g.ne)
        p0 = anchor if anchor is not None else start_fn(g, d)
        s = bu.branch_flows(g, p0).flatten()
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
        if anchor is not None and hasattr(anchor, "full_y"):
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

        self.p.stdin.write(f"{jl_arm} {int(anchor is not None)} {tol} {max_iter} {max_wall}\n")
        self.p.stdin.flush()
        resp = self._wait_done()
        wall_ms = (perf_counter() - t0) * 1000.0

        if resp.startswith("ERR "):
            err_msg = resp[4:].strip()[:120]
            return None, dict(ok=False, error=err_msg), dict(
                wall_ms=wall_ms, setup_ms=0.0, sym_ms=0.0, native_ms=wall_ms,
                iters=0, status=f"ERR:{err_msg}", backend=jl_arm, vram_free_mb=-1.0,
            )

        parts = resp.split()
        _, backend, status, it_s, obj_s, pf_s, dual_s, model_ms_s, sym_ms_s, solve_ms_s, _rest_s, vram_s = parts
        model_ms = float(model_ms_s)
        sym_ms = float(sym_ms_s)
        solve_ms = float(solve_ms_s)
        vram_free_mb = float(vram_s)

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
        flow_err = float(np.max(np.abs(bu.branch_flows(g, q).flatten() - (x[l : l + 2 * k] + 1j * x[l + 2 * k :]))))
        sent_price = float(np.max(np.abs(thermal[:, ~mask]), initial=0.0))
        audit = audit_fn(g, q, d, bounds, q.angle)
        obj = float(obj_s)
        if audit["ok"] and (
            not np.isfinite(obj)
            or abs(audit["cost"] - obj) > 1e-4 * max(1.0, abs(obj))
            or not np.isfinite(flow_err)
            or flow_err >= 1e-5
            or not np.isfinite(sent_price)
            or sent_price >= 1e-5
        ):
            audit.update(ok=False, error=f"aux_mismatch(flow={flow_err:.2e},sent={sent_price:.2e})")
        total_ms = (perf_counter() - t0) * 1000.0
        # Total solver time inside Julia (model build + symbolic setup + numeric solve)
        jl_total_ms = model_ms + sym_ms + solve_ms
        return (q if audit["ok"] else None), audit, dict(
            wall_ms=total_ms, setup_ms=model_ms, sym_ms=sym_ms, native_ms=solve_ms,
            jl_total_ms=jl_total_ms, iters=int(it_s), status=status, backend=backend,
            vram_free_mb=vram_free_mb,
        )


def solve_ipopt_cap(lib, ipopt_dll, grid, bounds, demand, start_fn, audit_fn, point_cls, anchor=None, max_wall=60.0, max_iter=350):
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
        lib.set_num_option(ptr, b"max_wall_time", float(max_wall))
        lib.set_int_option(ptr, b"max_iter", int(max_iter))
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


def run_benchmark(mode_arg: str, out_csv: Path):
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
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

    lib_ip, ipopt_dll, _cookies = bu.load_julia_ipopt_libs()
    jl_dir = V9 / "tmp_sota_jl"
    jl = SotaJuliaWorker(jl_dir)
    print(f"Julia SOTA worker: {jl.info}", flush=True)

    # Warm up ALL Julia backends (cold + warm on case118__sad + cold on case2000_goc for GPU)
    w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    wg, wb, wd, _ = v9_mat.convert(w_raw)
    w2_raw = (CASES_DIR / "pglib_opf_case2000_goc.m").read_bytes()
    w2g, w2b, w2d, _ = v9_mat.convert(w2_raw)
    for warm_arm in ("mumps", "pardiso_1t_cond", "pardiso_8t_cond", "cudss_cond", "cudss_shift"):
        wtol = 1e-8 if "cudss" in warm_arm else 1e-9
        wp0, au0, info0 = jl.solve(warm_arm, wg, wb, wd * 0.95, v9_start._transformer_start, v9_audit.verify, v9_start.Point, None, tol=wtol, max_iter=150, max_wall=60.0)
        wp1, au1, info1 = jl.solve(warm_arm, wg, wb, wd * 1.0, v9_start._transformer_start, v9_audit.verify, v9_start.Point, wp0, tol=wtol, max_iter=150, max_wall=60.0)
        print(f"  JIT warmup {warm_arm:16s}: cold={au0.get('ok')}({info0['native_ms']:.1f}ms) warm={au1.get('ok')}({info1['native_ms']:.1f}ms) backend={info1['backend']}", flush=True)
    # Warmup medium grid on GPU so larger-grid CUDA kernels are compiled before timing
    for warm_arm in ("cudss_cond", "cudss_shift"):
        _, au2, info2 = jl.solve(warm_arm, w2g, w2b, w2d, v9_start._transformer_start, v9_audit.verify, v9_start.Point, None, tol=1e-8, max_iter=150, max_wall=60.0)
        print(f"  GPU 2k warmup {warm_arm:13s}: ok={au2.get('ok')} sym={info2['sym_ms']:.1f}ms solve={info2['native_ms']:.1f}ms vram={info2['vram_free_mb']}MB", flush=True)
    # Post-JIT check on 118
    for warm_arm in ("mumps", "pardiso_1t_cond", "pardiso_8t_cond", "cudss_cond"):
        wtol = 1e-8 if "cudss" in warm_arm else 1e-9
        _, au2, info2 = jl.solve(warm_arm, wg, wb, wd, v9_start._transformer_start, v9_audit.verify, v9_start.Point, None, tol=wtol, max_iter=150, max_wall=60.0)
        print(f"  Post-JIT check {warm_arm:12s}: ok={au2.get('ok')} wall={info2['wall_ms']:.1f}ms sym={info2['sym_ms']:.1f}ms solve={info2['native_ms']:.1f}ms", flush=True)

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
        if arm == "ipopt_mumps":
            pt, au, info = solve_ipopt_cap(lib_ip, ipopt_dll, g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor, max_wall=max_wall, max_iter=max(350, max_iter))
            info.update(setup_ms=0.0, sym_ms=0.0, backend="IPOPT/MUMPS", vram_free_mb=-1.0)
            return pt, au, info
        jl_map = {
            "madnlp_mumps": ("mumps", 1e-9),
            "madnlp_pardiso_1t": ("pardiso_1t_cond", 1e-9),
            "madnlp_pardiso_8t": ("pardiso_8t_cond", 1e-9),
            "madnlp_cudss": ("cudss_cond", 1e-8),
            "madnlp_cudss_shift": ("cudss_shift", 1e-8),
        }
        jl_arm, tol = jl_map[arm]
        return jl.solve(jl_arm, g9, b9, dem, v9_start._transformer_start, v9_audit.verify, v9_start.Point, anchor, tol=tol, max_iter=max_iter, max_wall=max_wall)

    fieldnames = [
        "suite", "case", "nb", "ng", "ne", "scale", "mode", "repeat", "arm", "backend",
        "ok", "ext_ok", "wall_ms", "setup_ms", "sym_ms", "native_ms", "iters", "status",
        "vram_free_mb", "cost", "kkt", "pf", "ineq",
    ]

    all_rows = []
    try:
        with out_csv.open("w", newline="", encoding="utf-8") as fout:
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
                    vram_free_mb=info.get("vram_free_mb", -1.0),
                    cost=au["cost"] if ok else "",
                    kkt=kkt if ok else "", pf=pf if ok else "", ineq=ineq if ok else "",
                )
                writer.writerow(row)
                all_rows.append(row)
                return ok, row

            if mode_arg == "smoke":
                smoke_cases = ["pglib_opf_case118_ieee__sad", "pglib_opf_case2000_goc", "pglib_opf_case6495_rte"]
                smoke_arms = ["v9_1t", "v9_8t", "madnlp_cudss", "madnlp_pardiso_1t", "madnlp_pardiso_8t", "ipopt_mumps", "madnlp_mumps"]
                for stem in smoke_cases:
                    p, spec = by_stem[stem]
                    g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
                    grid_a = ext_a.load(p)
                    peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                    print(f"\n=== SMOKE {stem} (nb={g9.nb}) ===", flush=True)
                    for arm in smoke_arms:
                        pt, au, info = run_arm(arm, g9, b9, d9, None, None, max_iter=250, max_wall=45.0)
                        ok, row = record("smoke", stem, g9, 1.0, "cold", 0, arm, pt, au, info, grid_a, peer_b, d9)
                        print(
                            f"  {arm:18s}: ok={ok} ext={row['ext_ok']} wall={row['wall_ms']:8.1f}ms "
                            f"sym={row['sym_ms']:6.1f}ms solve={row['native_ms']:8.1f}ms it={row['iters']:3d} "
                            f"st={row['status']} vram={row['vram_free_mb']}MB kkt={row['kkt']}",
                            flush=True,
                        )
                    fout.flush()

            if mode_arg in ("flagship", "all"):
                flag_arms = ["v9_1t", "v9_8t", "madnlp_cudss", "madnlp_cudss_shift", "madnlp_pardiso_8t", "madnlp_pardiso_1t", "ipopt_mumps", "madnlp_mumps"]
                print("\n========== SUITE B: FLAGSHIP 6 LARGE GRIDS (NOMINAL 1.0, 2 REVERSED ORDERS) ==========", flush=True)
                for ci, stem in enumerate(FLAGSHIP_6):
                    p, spec = by_stem[stem]
                    g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
                    grid_a = ext_a.load(p)
                    peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                    for rep in (0, 1):
                        shift = ci % len(flag_arms)
                        order = flag_arms[shift:] + flag_arms[:shift]
                        if rep == 1:
                            order = list(reversed(order))
                        print(f"[Flagship {ci+1}/6] {stem} (nb={g9.nb}) rep={rep}", flush=True)
                        for arm in order:
                            # Give large grids 120s cap & 350 iters for SOTA solvers so 30k/78k get a full fair run
                            mw = 120.0 if g9.nb >= 20000 else 60.0
                            mi = 350 if g9.nb >= 20000 else 250
                            pt, au, info = run_arm(arm, g9, b9, d9, None, None, max_iter=mi, max_wall=mw)
                            ok, row = record("flagship", stem, g9, 1.0, "cold", rep, arm, pt, au, info, grid_a, peer_b, d9)
                            print(
                                f"    {arm:18s}: ok={ok} wall={row['wall_ms']:9.1f}ms sym={row['sym_ms']:7.1f}ms "
                                f"solve={row['native_ms']:9.1f}ms it={row['iters']:3d} st={row['status']} vram={row['vram_free_mb']}MB",
                                flush=True,
                            )
                        fout.flush()

            if mode_arg in ("unseen14", "all"):
                unseen_arms = ["v9_1t", "v9_8t", "madnlp_cudss", "madnlp_pardiso_8t", "madnlp_pardiso_1t"]
                print("\n========== SUITE A: UNSEEN 14 DISJOINT GRIDS (0.97 & 1.02, COLD & WARM, 2 REVERSED ORDERS) ==========", flush=True)
                for ci, stem in enumerate(AUDIT_14):
                    p, spec = by_stem[stem]
                    g9, b9, d9, _ = v9_mat.convert(p.read_bytes())
                    d_seed = d9 * 0.95
                    grid_a = ext_a.load(p)
                    peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])

                    seeds = {}
                    seed_order = unseen_arms[ci % len(unseen_arms) :] + unseen_arms[: ci % len(unseen_arms)]
                    for arm in seed_order:
                        pt, au, info = run_arm(arm, g9, b9, d_seed, None, None, max_iter=160, max_wall=45.0)
                        ok, row = record("unseen14", stem, g9, 0.95, "seed", 0, arm, pt, au, info, grid_a, peer_b, d_seed)
                        seeds[arm] = pt if ok else None
                    fout.flush()
                    print(
                        f"[{ci+1:2d}/14] {stem:30s} nb={g9.nb:5d} seeds: "
                        + " ".join(f"{a}={'OK' if seeds[a] is not None else 'NO'}" for a in unseen_arms),
                        flush=True,
                    )

                    for rep in (0, 1):
                        for si, scale in enumerate((0.97, 1.02)):
                            for mi, mode in enumerate(("cold", "warm")):
                                shift = (ci + 2 * si + mi) % len(unseen_arms)
                                order = unseen_arms[shift:] + unseen_arms[:shift]
                                if rep == 1:
                                    order = list(reversed(order))
                                line_parts = []
                                for arm in order:
                                    dem = d9 * scale
                                    anchor = seeds[arm] if mode == "warm" else None
                                    pt, au, info = run_arm(arm, g9, b9, dem, anchor, d_seed, max_iter=160, max_wall=45.0)
                                    ok, row = record("unseen14", stem, g9, scale, mode, rep, arm, pt, au, info, grid_a, peer_b, dem)
                                    line_parts.append(f"{arm}:{row['wall_ms']:.1f}ms({'OK' if ok else 'NO'})")
                                fout.flush()
                                print(f"    rep{rep} @{scale:4.2f} {mode:4s} | " + " | ".join(line_parts), flush=True)
    finally:
        jl.close()
        for f in ("input.bin", "output.bin"):
            fp = jl_dir / f
            if fp.exists():
                fp.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "flagship", "unseen14", "all"], default="smoke")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or (V9 / ("results_v9_sota_smoke.csv" if args.mode == "smoke" else "results_v9_sota_2026-12-25.csv"))
    run_benchmark(args.mode, out)


if __name__ == "__main__":
    main()
