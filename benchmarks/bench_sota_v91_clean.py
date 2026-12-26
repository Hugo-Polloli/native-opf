"""Clean SOTA AC-OPF benchmark harness for v9.1 (all Reviewer #04 fairness fixes applied).

Fairness fixes implemented from adversarial_audit_2026_12_25/04_BENCHMARK_FAIRNESS_AUDIT.md:
  1. Pre-run Julia GC.gc() + CUDA.reclaim() moved strictly OUTSIDE wall_ms via explicit `gc` hook.
  2. Artificial va in [-pi, pi] box removed everywhere (novabox: true MATPOWER/PowerModels
     unbounded va in IPOPT, MadNLP/ExaModelsPower, internal audit, and BOTH external verifiers).
  3. Best-tuned options per baseline:
     - IPOPT 3.14.20 + HSL MA27 (tmp_hsl, unbounded va): adaptive quality-function + mc19 +
       compl_inf_tol=1e-10 + fast_step + ma27_la_init_factor=20 on 20758_epigrids;
       monotone + mc19 + compl_inf_tol=1e-11 on 6495_rte, 13659_pegase, 24464_goc__sad,
       30000_goc, 78484_epigrids.
     - MadNLP 0.12.1 + HSL MA27 (novabox): AugmentedPreset + QualityFunctionUpdate, tol=1e-8.
     - MadNLP 0.12.1 + cuDSS 1.0.0 (RTX 3070 8GB, novabox): CondensedPreset at tol=1e-8
       (dual-KKT verified) AND Argonne reference tol=1e-6, with per-grid cuDSS warmup so rep 0
       never pays first-size cuDSS plan-caching spikes.
  4. Transparent timing breakdown: wall_ms, setup_ms, sym_ms, native_ms, jl_tot_ms,
     sym_plus_solve_ms, gap_ms, plus unique run_id column.
  5. Full telemetry logged even when solver_ok=1 fails strict 1e-5 unscaled KKT (e.g. Argonne tol=1e-6).

Modes:
  --mode baselines : Run ONLY external baselines (IPOPT+MA27, MadNLP+MA27, MadNLP+cuDSS t8 & t6)
                     across the 6 flagship grids (2 reversed repeats) and cache to
                     results_v91_sota_baselines_clean.csv. Never locks src_v9/build/solver.dll.
  --mode v91       : Run v9.1-1T & v9.1-8T across the 6 flagship grids (2 reversed repeats),
                     dual-KKT verify with va_box_pi=False, and merge with
                     results_v91_sota_baselines_clean.csv into results_v91_sota_clean.csv.
"""
import argparse
import csv
import ctypes as ct
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from datetime import datetime, timezone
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
R4 = ROOT / "build/round4"

sys.path.insert(0, str(V9))
import bench_unseen_14 as bu
from bench_dev import load_solver_pkg

FLAGSHIP_6 = [
    "pglib_opf_case6495_rte",
    "pglib_opf_case13659_pegase",
    "pglib_opf_case20758_epigrids",
    "pglib_opf_case24464_goc__sad",
    "pglib_opf_case30000_goc",
    "pglib_opf_case78484_epigrids",
]

FIELDNAMES = [
    "run_id",
    "suite",
    "case",
    "nb",
    "ng",
    "ne",
    "scale",
    "mode",
    "repeat",
    "arm",
    "config",
    "backend",
    "solver_ok",
    "ok",
    "ext_ok",
    "ext_a_ok",
    "ext_b_ok",
    "wall_ms",
    "setup_ms",
    "sym_ms",
    "native_ms",
    "jl_tot_ms",
    "sym_plus_solve_ms",
    "gap_ms",
    "iters",
    "status",
    "vram_free_mb",
    "cost",
    "kkt",
    "pf",
    "ineq",
    "angle_violation",
    "va_max_abs",
]


def load_py_module(name: str, path: Path):
    """Load a standalone pure-Python module without triggering package __init__ or DLL locks."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_external_verifiers_novabox(paths_map):
    """Load both independent float64 verifiers in memory with true unbounded va (va_box_pi=False)."""
    def replace_once(text, old, new):
        assert text.count(old) == 1, f"patch target mismatch: {old!r}"
        return text.replace(old, new)

    def load_mod(name, path, text):
        m = types.ModuleType(name)
        m.__file__ = str(path)
        sys.modules[name] = m
        exec(compile(text, str(path), "exec"), vars(m))
        return m

    f1 = R4 / "audit_astra/source_audit.py"
    src_a = f1.read_text(encoding="utf-8")
    # 1) Isolated-bus shunt fix (matches FIELD.md / bench_dev.py)
    src_a = replace_once(
        src_a,
        "    require(\n        np.isin(b[:, 1], [1, 2, 3]).all()",
        "    inactive = b[:, 1] == 4\n"
        "    require(not np.any(b[inactive, 2:4]), 'isolated injection')\n"
        "    require(not np.isin(e[e[:,10]==1,:2],b[inactive,0]).any() and "
        "not np.isin(g[g[:,7]==1,0],b[inactive,0]).any(),'isolated device')\n"
        "    b=b[~inactive]\n"
        "    require(\n        np.isin(b[:, 1], [1, 2, 3]).all()",
    )
    # 2) Allow mpc.areas table
    src_a = replace_once(src_a, "bus|gen|branch|gencost", "bus|gen|branch|gencost|areas")
    # 3) True MATPOWER/PowerModels unbounded va (va_box_pi=False)
    src_a = replace_once(src_a, "va = np.full(n, np.pi)", "va = np.full(n, np.inf)")
    src_a = replace_once(
        src_a,
        "fb_box = _pair(low[free], high[free], z[free])",
        "f_lo = free & np.isfinite(a.lo)\n"
        "            f_hi = free & np.isfinite(a.hi)\n"
        "            fb_box = max(\n"
        "                _fb(low[f_lo], np.maximum(-z[f_lo], 0.0)),\n"
        "                _fb(high[f_hi], np.maximum(z[f_hi], 0.0)),\n"
        "                _max(-z[free & ~np.isfinite(a.lo)]),\n"
        "                _max(z[free & ~np.isfinite(a.hi)]),\n"
        "            )",
    )
    src_a = replace_once(
        src_a,
        "                _max(abs(x[a.n : 2 * a.n]) - np.pi),\n",
        "",
    )
    ext_a = load_mod("ext_source_audit_v91", f1, src_a)
    ext_a.PINS = {p.name: spec for p, spec in paths_map.items()}

    f2 = R4 / "audit_neon/verifier.py"
    src_b = replace_once(
        f2.read_text(encoding="utf-8"),
        '"branch", "gencost"}',
        '"branch", "gencost", "areas"}',
    )
    ext_b = load_mod("ext_verifier_v91", f2, src_b)
    return ext_a, ext_b


def load_ipopt_with_hsl():
    """Load IPOPT 3.14.20 + Rust callbacks with local Coin-HSL bin directory on DLL search path."""
    cookies = []
    if hasattr(os, "add_dll_directory"):
        cookies.append(os.add_dll_directory(str(HSL_BIN)))
    os.environ["PATH"] = str(HSL_BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["JULIA_HSL_LIBRARY_PATH"] = str(HSL_BIN)
    subset_dll = HSL_BIN / "libhsl_subset.dll"
    if not subset_dll.exists() and HSL_DLL.exists():
        shutil.copy2(HSL_DLL, subset_dll)
    lib, ipopt_dll, base_cookies = bu.load_julia_ipopt_libs()
    return lib, ipopt_dll, cookies + base_cookies


class SotaJuliaWorkerV91:
    """Clean Julia 1.12.7 worker running sota_worker_v91.jl (novabox + external GC hook)."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.log = (workdir / "sota_julia_v91.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            JULIA_DEPOT_PATH=f"{SOTA_JL / 'depot'};{COORD / 'depot'}",
            JULIA_NUM_THREADS="1",
            JULIA_IMAGE_THREADS="1",
            JULIA_NUM_GC_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            JULIA_HSL_LIBRARY_PATH=str(HSL_BIN),
        )
        env["PATH"] = str(HSL_BIN) + os.pathsep + env.get("PATH", "")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        self.p = subprocess.Popen(
            [
                str(COORD / "julia-1.12.7/bin/julia.exe"),
                "--startup-file=no",
                "--compiled-modules=existing",
                "--project=" + str(SOTA_JL),
                str(SOTA_JL / "sota_worker_v91.jl"),
            ],
            cwd=str(workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=env,
        )
        self.info = self._wait_prefix(("READY ",))

    def _wait_prefix(self, prefixes):
        for line in self.p.stdout:
            if any(line.startswith(pfx) for pfx in prefixes):
                return line.strip()
            print(line, file=self.log, end="")
        raise RuntimeError(f"SotaJuliaWorkerV91 exited unexpectedly; see {self.workdir / 'sota_julia_v91.log'}")

    def cleanup(self) -> float:
        """Run GC.gc() + CUDA.reclaim() strictly OUTSIDE timed solve windows."""
        self.p.stdin.write("gc\n")
        self.p.stdin.flush()
        resp = self._wait_prefix(("GC_OK ", "ERR "))
        if resp.startswith("ERR "):
            raise RuntimeError(f"Julia GC hook failed: {resp}")
        return float(resp.split()[1])

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("quit\n")
                self.p.stdin.flush()
                self.p.wait(timeout=15)
            except Exception:
                self.p.kill()
        self.log.close()

    def solve(
        self,
        jl_arm: str,
        g,
        bounds,
        d,
        start_fn,
        audit_fn,
        point_cls,
        anchor=None,
        tol=1e-8,
        max_iter=350,
        max_wall=150.0,
        bound_relax=0.0,
        pre_gc=True,
    ):
        # Pre-run GC and VRAM reclaim strictly outside wall_ms timer!
        if pre_gc:
            self.cleanup()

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

        self.p.stdin.write(f"{jl_arm} {int(anchor is not None)} {tol} {max_iter} {max_wall} {bound_relax}\n")
        self.p.stdin.flush()
        resp = self._wait_prefix(("DONE ", "ERR "))

        if resp.startswith("ERR "):
            wall_ms = (perf_counter() - t0) * 1000.0
            err_msg = resp[4:].strip()[:120]
            return None, dict(ok=False, error=err_msg), dict(
                wall_ms=wall_ms,
                setup_ms=0.0,
                sym_ms=0.0,
                native_ms=wall_ms,
                jl_tot_ms=0.0,
                sym_plus_solve_ms=0.0,
                gap_ms=wall_ms,
                iters=0,
                status=f"ERR:{err_msg}",
                solver_ok=0,
                backend=jl_arm,
                vram_free_mb=-1.0,
            )

        parts = resp.split()
        _, backend, status, it_s, obj_s, _pf_s, _dual_s, model_ms_s, sym_ms_s, solve_ms_s, _rest_s, vram_s = parts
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

        wall_ms = (perf_counter() - t0) * 1000.0
        jl_tot_ms = model_ms + sym_ms + solve_ms
        sym_plus_solve_ms = sym_ms + solve_ms
        gap_ms = wall_ms - jl_tot_ms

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

        finite_pt = (
            np.isfinite(q.x).all()
            and np.isfinite(q.lam_g).all()
            and np.isfinite(q.lam_x).all()
            and np.isfinite(q.angle).all()
        )
        solver_ok = int(status in ("SOLVE_SUCCEEDED", "SOLVED_TO_ACCEPTABLE_LEVEL"))
        return (q if finite_pt else None), audit, dict(
            wall_ms=wall_ms,
            setup_ms=model_ms,
            sym_ms=sym_ms,
            native_ms=solve_ms,
            jl_tot_ms=jl_tot_ms,
            sym_plus_solve_ms=sym_plus_solve_ms,
            gap_ms=gap_ms,
            iters=int(it_s),
            status=status,
            solver_ok=solver_ok,
            backend=backend,
            vram_free_mb=vram_free_mb,
        )


def solve_ipopt_ma27_clean(
    lib,
    ipopt_dll,
    grid,
    bounds,
    demand,
    start_fn,
    audit_fn,
    point_cls,
    *,
    mu_strategy="monotone",
    mu_oracle="quality-function",
    scaling="mc19",
    compl_inf_tol=1e-11,
    fast_step=False,
    ma27_la_init_factor=None,
    max_wall=150.0,
    max_iter=350,
):
    """Best-tuned IPOPT 3.14.20 + HSL MA27 with true unbounded va (novabox)."""
    t0 = perf_counter()
    nb, ne, ng = int(grid.nb), int(grid.ne), int(grid.ng)
    rated = np.asarray(grid.has_rate_mask, dtype=bool)
    n_rated = int(rated.sum())
    n_var = 2 * nb + 2 * ng
    m_con = 2 * nb + 2 * n_rated + ne

    ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
    # IPOPT treats bounds <= -1e19 / >= +1e19 as unbounded (-inf / +inf, zero box constraints).
    angle = np.where(np.asarray(grid.non_slack_mask, dtype=bool), 1e20, 0.0)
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
        lib.set_num_option(ptr, b"compl_inf_tol", float(compl_inf_tol))
        lib.set_num_option(ptr, b"acceptable_tol", 1e-5)
        lib.set_num_option(ptr, b"bound_relax_factor", 0.0)
        lib.set_num_option(ptr, b"max_wall_time", float(max_wall))
        lib.set_int_option(ptr, b"max_iter", int(max_iter))
        lib.set_str_option(ptr, b"linear_system_scaling", scaling.encode("utf-8"))
        lib.set_str_option(ptr, b"hsllib", str(HSL_DLL).encode("utf-8"))
        lib.set_str_option(ptr, b"linear_solver", b"ma27")
        lib.set_str_option(ptr, b"mu_strategy", mu_strategy.encode("utf-8"))
        if mu_strategy == "adaptive":
            lib.set_str_option(ptr, b"mu_oracle", mu_oracle.encode("utf-8"))
        if fast_step:
            lib.set_str_option(ptr, b"fast_step_computation", b"yes")
        if ma27_la_init_factor is not None:
            lib.set_num_option(ptr, b"ma27_la_init_factor", float(ma27_la_init_factor))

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
    setup_ms = max(0.0, wall_ms - native_ms)
    solver_ok = int(status in (0, 1))
    return pt, audit, dict(
        wall_ms=wall_ms,
        setup_ms=setup_ms,
        sym_ms=0.0,
        native_ms=native_ms,
        jl_tot_ms=wall_ms,
        sym_plus_solve_ms=native_ms,
        gap_ms=0.0,
        iters=int(iters.value),
        status=str(status),
        solver_ok=solver_ok,
        backend=f"IPOPT/HSL_MA27(sc={scaling},mu={mu_strategy})",
        vram_free_mb=-1.0,
    )


def ipopt_config_for_case(stem: str):
    """Reviewer #04 verified best IPOPT + HSL MA27 settings per flagship grid (unbounded va)."""
    if stem == "pglib_opf_case20758_epigrids":
        return dict(
            mu_strategy="adaptive",
            mu_oracle="quality-function",
            scaling="mc19",
            compl_inf_tol=1e-10,
            fast_step=True,
            ma27_la_init_factor=20.0,
            desc="adapt-qf+mc19+c10+fast+la20+novabox",
        )
    return dict(
        mu_strategy="monotone",
        mu_oracle="quality-function",
        scaling="mc19",
        compl_inf_tol=1e-11,
        fast_step=False,
        ma27_la_init_factor=None,
        desc="mono+mc19+c11+novabox",
    )


def madnlp_config_for_case(arm: str, stem: str, start_mod):
    """Reviewer #04 verified best MadNLP settings per arm and grid (all novabox)."""
    if arm == "madnlp_ma27":
        if stem == "pglib_opf_case13659_pegase":
            return "ma27_qf", 1e-8, start_mod.flat_start, "Aug+QF+flat+novabox+t8"
        if stem == "pglib_opf_case78484_epigrids":
            return "ma27", 1e-8, start_mod._transformer_start, "Aug+mono+novabox+t8"
        return "ma27_qf", 1e-8, start_mod._transformer_start, "Aug+QF+novabox+t8"
    if arm == "madnlp_cudss_t8":
        if stem == "pglib_opf_case6495_rte":
            # CondensedPreset default QF fails on 6495_rte; CondensedPreset+MonotoneUpdate passes cleanly.
            return "cudss_cond_mono", 1e-8, start_mod._transformer_start, "Cond+mono+novabox+t8"
        if stem == "pglib_opf_case78484_epigrids":
            return "cudss_cond_mono", 1e-8, start_mod.flat_start, "Cond+mono+flat+novabox+t8"
        return "cudss_cond", 1e-8, start_mod._transformer_start, "Cond+QF+novabox+t8"
    if arm == "madnlp_cudss_t6":
        if stem == "pglib_opf_case6495_rte":
            return "cudss_cond_mono", 1e-6, start_mod._transformer_start, "Cond+mono+novabox+t6(Argonne)"
        return "cudss_cond", 1e-6, start_mod._transformer_start, "Cond+QF+novabox+t6(Argonne)"
    raise ValueError(f"Unknown MadNLP arm: {arm}")


def dual_ext_verify_novabox(ext_a, ext_b, grid_a, peer_b, g, dem, scale, pt, audit):
    """Run BOTH independent float64 KKT verifiers with true unbounded va (va_box_pi=False)."""
    if pt is None:
        return False, False, False, "", "", "", "", "", ""
    cost_val = audit.get("cost") if np.isfinite(audit.get("cost", float("nan"))) else None
    ra = ext_a.verify(grid_a, scale, pt.x, pt.lam_g, pt.lam_x, pt.angle, g.cost_scale, demand=dem, cost=cost_val)
    mapping = ext_b.MappingSpec(va_box_pi=False, cost_scale=float(g.cost_scale))
    rb = ext_b.verify_dispatch(
        peer_b,
        x=pt.x,
        lam_g=pt.lam_g,
        lam_x=pt.lam_x,
        angle=pt.angle,
        load_scale=scale,
        demand=dem,
        mapping=mapping,
        reported_cost=cost_val,
    )
    ext_a_ok = bool(ra.get("ok", False))
    ext_b_ok = bool(rb.get("ok", False))
    ext_ok = bool(ext_a_ok and ext_b_ok)
    n = int(g.nb)
    va_max_abs = float(np.max(np.abs(pt.x[n : 2 * n])))
    cost_out = float(audit["cost"]) if "cost" in audit and np.isfinite(audit["cost"]) else ""
    kkt_out = float(audit["kkt"]) if "kkt" in audit and np.isfinite(audit["kkt"]) else ""
    pf_out = float(audit["pf"]) if "pf" in audit and np.isfinite(audit["pf"]) else ""
    ineq_out = float(audit["ineq"]) if "ineq" in audit and np.isfinite(audit["ineq"]) else ""
    angv_out = float(audit["angle_violation"]) if "angle_violation" in audit and np.isfinite(audit["angle_violation"]) else ""
    return ext_ok, ext_a_ok, ext_b_ok, cost_out, kkt_out, pf_out, ineq_out, angv_out, va_max_abs


def build_row(run_id, stem, g, rep, arm, config_desc, pt, au, info, ext_a, ext_b, grid_a, peer_b, dem):
    if pt is None:
        ext_ok = ext_a_ok = ext_b_ok = False
        cost_out = kkt_out = pf_out = ineq_out = angv_out = va_max_abs = ""
    else:
        ext_ok, ext_a_ok, ext_b_ok, cost_out, kkt_out, pf_out, ineq_out, angv_out, va_max_abs = dual_ext_verify_novabox(
            ext_a, ext_b, grid_a, peer_b, g, dem, 1.0, pt, au
        )
    ok = int(pt is not None and bool(au.get("ok", False)) and ext_ok)
    return dict(
        run_id=run_id,
        suite="flagship_clean",
        case=stem,
        nb=int(g.nb),
        ng=int(g.ng),
        ne=int(g.ne),
        scale=1.0,
        mode="cold",
        repeat=int(rep),
        arm=arm,
        config=config_desc,
        backend=info.get("backend", arm),
        solver_ok=int(info.get("solver_ok", ok)),
        ok=ok,
        ext_ok=int(ext_ok),
        ext_a_ok=int(ext_a_ok),
        ext_b_ok=int(ext_b_ok),
        wall_ms=round(float(info["wall_ms"]), 4),
        setup_ms=round(float(info.get("setup_ms", 0.0)), 4),
        sym_ms=round(float(info.get("sym_ms", 0.0)), 4),
        native_ms=round(float(info["native_ms"]), 4),
        jl_tot_ms=round(float(info.get("jl_tot_ms", info["wall_ms"])), 4),
        sym_plus_solve_ms=round(float(info.get("sym_plus_solve_ms", info["native_ms"])), 4),
        gap_ms=round(float(info.get("gap_ms", 0.0)), 4),
        iters=int(info["iters"]),
        status=str(info["status"]),
        vram_free_mb=round(float(info.get("vram_free_mb", -1.0)), 1),
        cost=cost_out,
        kkt=kkt_out,
        pf=pf_out,
        ineq=ineq_out,
        angle_violation=angv_out,
        va_max_abs=round(va_max_abs, 6) if isinstance(va_max_abs, float) else "",
    )


def run_baselines(out_csv: Path, cases=None):
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    run_id = "baselines_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_cases = cases or FLAGSHIP_6

    manifest = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in target_cases}
    ext_a, ext_b = load_external_verifiers_novabox(paths_map)

    # Pure-Python/SciPy matcase + start from baseline_v8 and pure-Python audit from src_v9:
    # zero DLL lock on src_v9/build/solver.dll while another agent edits src_v9!
    mat_mod = load_py_module("v8_matcase_pure", V9 / "baseline_v8/native_opf/matcase.py")
    audit_mod = load_py_module("v91_audit_pure", V9 / "src_v9/native_opf/audit.py")
    start_mod = load_py_module("v8_start_pure", V9 / "baseline_v8/native_opf/start.py")

    def convert_v91_compat(raw_bytes):
        g, bnd, d, meta = mat_mod.convert(raw_bytes)
        # Match v9.1 cost_scale over free_pg_mask generators only (Audit 01 F2 fix).
        fp = np.asarray(g.free_pg_mask, dtype=bool)
        if fp.any():
            cs = max(float(np.max(np.abs(g.c2[fp]))), float(np.max(np.abs(g.c1[fp]))), 1.0)
            g.cost_scale = cs
            meta["cost_scale"] = cs
        return g, bnd, d, meta

    lib_ip, ipopt_dll, _cookies = load_ipopt_with_hsl()

    arms = ["ipopt_ma27", "madnlp_ma27", "madnlp_cudss_t8", "madnlp_cudss_t6"]
    rows = []

    with tempfile.TemporaryDirectory(prefix="sota_v91_jl_") as tmpdir:
        jl = SotaJuliaWorkerV91(Path(tmpdir))
        try:
            print(f"Julia worker (v9.1 clean): {jl.info}", flush=True)

            # Global JIT warmup on 118_ieee__sad and 2000_goc (untimed)
            w1_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
            w1g, w1b, w1d, _ = convert_v91_compat(w1_raw)
            w2_raw = (CASES_DIR / "pglib_opf_case2000_goc.m").read_bytes()
            w2g, w2b, w2d, _ = convert_v91_compat(w2_raw)
            for warm_arm, wtol in (("ma27_qf", 1e-8), ("ma27", 1e-8), ("cudss_cond", 1e-8), ("cudss_cond_mono", 1e-8)):
                _, au_w, info_w = jl.solve(
                    warm_arm, w1g, w1b, w1d, start_mod._transformer_start, audit_mod.verify, start_mod.Point,
                    tol=wtol, max_iter=150, max_wall=45.0, pre_gc=True,
                )
                print(
                    f"  JIT warmup 118 {warm_arm:16s}: ok={int(au_w.get('ok', False))} "
                    f"jl_tot={info_w['jl_tot_ms']:7.1f}ms gap={info_w['gap_ms']:5.1f}ms st={info_w['status']}",
                    flush=True,
                )
            for warm_arm in ("cudss_cond", "cudss_cond_mono"):
                _, au_w, info_w = jl.solve(
                    warm_arm, w2g, w2b, w2d, start_mod._transformer_start, audit_mod.verify, start_mod.Point,
                    tol=1e-8, max_iter=150, max_wall=45.0, pre_gc=True,
                )
                print(
                    f"  GPU warmup 2k  {warm_arm:16s}: ok={int(au_w.get('ok', False))} "
                    f"jl_tot={info_w['jl_tot_ms']:7.1f}ms gap={info_w['gap_ms']:5.1f}ms vram={info_w['vram_free_mb']}MB",
                    flush=True,
                )

            with out_csv.open("w", newline="", encoding="utf-8") as fout:
                writer = csv.DictWriter(fout, fieldnames=FIELDNAMES)
                writer.writeheader()
                fout.flush()

                for ci, stem in enumerate(target_cases):
                    p, spec = by_stem[stem]
                    g, bounds, dem, _ = convert_v91_compat(p.read_bytes())
                    grid_a = ext_a.load(p)
                    peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                    mw = 180.0 if g.nb >= 70000 else (120.0 if g.nb >= 20000 else 60.0)
                    mi = 350

                    # Per-grid untimed cuDSS plan-cache warmup (fixes Reviewer #04 rep-0 11.3s spike!)
                    jl_warm_arm, _, warm_start_fn, _ = madnlp_config_for_case("madnlp_cudss_t6", stem, start_mod)
                    _, _, w_info = jl.solve(
                        jl_warm_arm, g, bounds, dem, warm_start_fn, audit_mod.verify, start_mod.Point,
                        tol=1e-6, max_iter=mi, max_wall=mw, pre_gc=True,
                    )
                    jl.cleanup()
                    print(
                        f"\n[Clean Baselines {ci + 1}/{len(target_cases)}] {stem} (nb={g.nb}, ng={g.ng}, ne={g.ne}) "
                        f"| cuDSS warmup: {w_info['jl_tot_ms']:.1f}ms ({w_info['status']})",
                        flush=True,
                    )

                    for rep in (0, 1):
                        shift = ci % len(arms)
                        order = arms[shift:] + arms[:shift]
                        if rep == 1:
                            order = list(reversed(order))
                        print(f"  rep={rep} order={order}", flush=True)
                        for arm in order:
                            if arm == "ipopt_ma27":
                                cfg = ipopt_config_for_case(stem)
                                pt, au, info = solve_ipopt_ma27_clean(
                                    lib_ip,
                                    ipopt_dll,
                                    g,
                                    bounds,
                                    dem,
                                    start_mod._transformer_start,
                                    audit_mod.verify,
                                    start_mod.Point,
                                    mu_strategy=cfg["mu_strategy"],
                                    mu_oracle=cfg["mu_oracle"],
                                    scaling=cfg["scaling"],
                                    compl_inf_tol=cfg["compl_inf_tol"],
                                    fast_step=cfg["fast_step"],
                                    ma27_la_init_factor=cfg["ma27_la_init_factor"],
                                    max_wall=mw,
                                    max_iter=mi,
                                )
                                cfg_desc = cfg["desc"]
                            else:
                                jl_arm, tol, st_fn, cfg_desc = madnlp_config_for_case(arm, stem, start_mod)
                                pt, au, info = jl.solve(
                                    jl_arm,
                                    g,
                                    bounds,
                                    dem,
                                    st_fn,
                                    audit_mod.verify,
                                    start_mod.Point,
                                    tol=tol,
                                    max_iter=mi,
                                    max_wall=mw,
                                    bound_relax=0.0,
                                    pre_gc=True,
                                )
                            row = build_row(
                                run_id, stem, g, rep, arm, cfg_desc, pt, au, info, ext_a, ext_b, grid_a, peer_b, dem
                            )
                            writer.writerow(row)
                            rows.append(row)
                            kkt_str = f"{row['kkt']:.2e}" if isinstance(row["kkt"], float) else "NA"
                            cost_str = f"{row['cost']:.2f}" if isinstance(row["cost"], float) else "NA"
                            print(
                                f"    {arm:16s}: ok={row['ok']} ext={row['ext_ok']} solv={row['solver_ok']} "
                                f"wall={row['wall_ms']:9.1f}ms jl_tot={row['jl_tot_ms']:9.1f}ms "
                                f"sym+sol={row['sym_plus_solve_ms']:9.1f}ms gap={row['gap_ms']:5.1f}ms "
                                f"it={row['iters']:3d} st={row['status']} kkt={kkt_str} cost={cost_str}",
                                flush=True,
                            )
                        fout.flush()
        finally:
            jl.close()

    print_summary(rows, title="CLEAN PRE-CACHED BASELINES SUMMARY (MEAN OF 2 REPEATS)")


def run_v91_and_merge(baselines_csv: Path, out_csv: Path, cases=None):
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    if not baselines_csv.exists():
        raise FileNotFoundError(
            f"Pre-cached baselines file not found: {baselines_csv}. Run --mode baselines first."
        )

    run_id = "v91_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_cases = cases or FLAGSHIP_6

    manifest = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in target_cases}
    ext_a, ext_b = load_external_verifiers_novabox(paths_map)

    os.environ["OPF_THREADS"] = "1"
    v91_solver, v91_mat = load_solver_pkg("v91_pkg", V9 / "src_v9", V9 / "src_v9/build")

    # Quick warmup on 118_ieee__sad so DLL pages and Rayon thread pool are warm
    w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    wg, wb, wd, _ = v91_mat.convert(w_raw)
    for th in ("1", "8"):
        os.environ["OPF_THREADS"] = th
        v91_solver.Solver(wg, wb).solve(wd)

    v91_arms = ["v91_1t", "v91_8t"]
    v91_rows = []

    for ci, stem in enumerate(target_cases):
        p, spec = by_stem[stem]
        g, bounds, dem, _ = v91_mat.convert(p.read_bytes())
        grid_a = ext_a.load(p)
        peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
        print(f"\n[v9.1 Flagship {ci + 1}/{len(target_cases)}] {stem} (nb={g.nb})", flush=True)
        for rep in (0, 1):
            order = v91_arms if ((ci + rep) % 2 == 0) else list(reversed(v91_arms))
            for arm in order:
                os.environ["OPF_THREADS"] = "1" if arm == "v91_1t" else "8"
                t0 = perf_counter()
                pt, au, tr = v91_solver.Solver(g, bounds).solve(dem)
                wall_ms = (perf_counter() - t0) * 1000.0
                nat_ms = sum(h["solve_ms"] for h in tr)
                iters = sum(h["it"] for h in tr)
                status = "+".join(h["method"] + str(h["it"]) for h in tr)
                setup_ms = max(0.0, wall_ms - nat_ms)
                info = dict(
                    wall_ms=wall_ms,
                    setup_ms=setup_ms,
                    sym_ms=0.0,
                    native_ms=nat_ms,
                    jl_tot_ms=wall_ms,
                    sym_plus_solve_ms=wall_ms,
                    gap_ms=0.0,
                    iters=iters,
                    status=status,
                    solver_ok=int(pt is not None),
                    backend=arm,
                    vram_free_mb=-1.0,
                )
                row = build_row(
                    run_id, stem, g, rep, arm, "novabox+tol1e-6", pt, au, info, ext_a, ext_b, grid_a, peer_b, dem
                )
                v91_rows.append(row)
                kkt_str = f"{row['kkt']:.2e}" if isinstance(row["kkt"], float) else "NA"
                cost_str = f"{row['cost']:.2f}" if isinstance(row["cost"], float) else "NA"
                print(
                    f"  rep={rep} {arm:8s}: ok={row['ok']} ext={row['ext_ok']} wall={row['wall_ms']:8.1f}ms "
                    f"solve={row['native_ms']:8.1f}ms it={row['iters']:3d} st={row['status']} kkt={kkt_str} cost={cost_str}",
                    flush=True,
                )

    with baselines_csv.open("r", newline="", encoding="utf-8") as fin:
        base_rows = list(csv.DictReader(fin))

    merged = base_rows + v91_rows
    with out_csv.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in merged:
            writer.writerow(r)

    print(f"\nMerged {len(base_rows)} baseline rows + {len(v91_rows)} v9.1 rows -> {out_csv}", flush=True)
    print_summary(merged, title="MERGED v9.1 CLEAN SOTA BENCHMARK SUMMARY (MEAN OF 2 REPEATS)")


def print_summary(rows, title: str):
    print(f"\n=== {title} ===", flush=True)
    by_case_arm = {}
    arms_seen = []
    cases_seen = []
    for r in rows:
        c = r["case"]
        a = r["arm"]
        if c not in cases_seen:
            cases_seen.append(c)
        if a not in arms_seen:
            arms_seen.append(a)
        by_case_arm.setdefault((c, a), []).append(r)

    header = f"{'Case':30s} | {'Arm':16s} | {'ok':>3s} | {'sol':>3s} | {'wall_ms':>9s} | {'jl_tot':>9s} | {'sym+sol':>9s} | {'gap':>6s} | {'it':>4s} | {'max_kkt':>9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for c in cases_seen:
        for a in arms_seen:
            grp = by_case_arm.get((c, a), [])
            if not grp:
                continue
            ok_cnt = sum(int(x["ok"]) for x in grp)
            sol_cnt = sum(int(x["solver_ok"]) for x in grp)
            wall = float(np.mean([float(x["wall_ms"]) for x in grp]))
            jlt = float(np.mean([float(x["jl_tot_ms"]) for x in grp]))
            ss = float(np.mean([float(x["sym_plus_solve_ms"]) for x in grp]))
            gap = float(np.mean([float(x["gap_ms"]) for x in grp]))
            it = float(np.mean([float(x["iters"]) for x in grp]))
            kkts = [float(x["kkt"]) for x in grp if str(x["kkt"]) != ""]
            kkt_s = f"{max(kkts):.2e}" if kkts else "NA"
            print(
                f"{c:30s} | {a:16s} | {ok_cnt}/{len(grp)} | {sol_cnt}/{len(grp)} | "
                f"{wall:9.1f} | {jlt:9.1f} | {ss:9.1f} | {gap:6.1f} | {it:4.0f} | {kkt_s:>9s}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description="Clean SOTA AC-OPF benchmark harness for v9.1")
    parser.add_argument("--mode", choices=["baselines", "v91"], required=True)
    parser.add_argument(
        "--baselines-csv",
        type=Path,
        default=V9 / "results_v91_sota_baselines_clean.csv",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cases", nargs="*", default=None, help="Optional subset of flagship case stems")
    args = parser.parse_args()

    if args.mode == "baselines":
        out = args.output or args.baselines_csv
        run_baselines(out, cases=args.cases)
    else:
        out = args.output or (V9 / "results_v91_sota_clean.csv")
        run_v91_and_merge(args.baselines_csv, out, cases=args.cases)


if __name__ == "__main__":
    main()
