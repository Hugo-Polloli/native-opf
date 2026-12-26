"""Final 5-repeat pinned interleaved SOTA, v9.1 N-1, AUDIT_14, and ISA ablation harness.

Strict ownership: writes only under v9_moonshot/results_final_5rep/ (and cleans up
temporary ablation DLLs in v9_moonshot/tmp_ablation/). Never modifies src_v9/.

Subcommands:
  --only n1         : Fresh v9.1 French RTE N-1 screening (1888_rte top 100 & 6495_rte top 100)
  --only unseen14   : Fresh v9.1 out-of-panel AUDIT_14 (0.97 / 1.02, cold & warm, 2 reversed orders)
  --only ablations  : Controlled ISA ablations (native AVX-512 vs x86-64-v3 AVX2 vs x86-64 scalar, 1T & 8T)
  --only flagship   : 5-repeat pinned interleaved flagship SOTA across 6 grids (with dual 30k cuDSS configs)
  --only summary    : Build results_final_5rep/final_5rep_summary.json from all CSVs
  --all             : Run n1, unseen14, ablations, flagship, and summary in sequence
"""
import argparse
import csv
import ctypes as ct
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
SRC_V9 = V9 / "src_v9"
SOTA_JL = V9 / "sota_julia"
HSL_BIN = V9 / "tmp_hsl/CoinHSL-archive.v2023.11.17.x86_64-w64-mingw32-libgfortran5/bin"
HSL_DLL = HSL_BIN / "libhsl.dll"
CASES_DIR = ROOT / "build/round9/rc/cases"
COORD = ROOT / "build/round3_rust/coordinator"
R4 = ROOT / "build/round4"
OUT_DIR = V9 / "results_final_5rep"
TMP_ABL = V9 / "tmp_ablation"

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

ABLATION_4 = [
    "pglib_opf_case6495_rte",
    "pglib_opf_case13659_pegase",
    "pglib_opf_case30000_goc",
    "pglib_opf_case78484_epigrids",
]

AUDIT_14 = list(bu.AUDIT_14)

FLAGSHIP_FIELDS = [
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
    "affinity_mask",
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

UNSEEN_FIELDS = [
    "case",
    "nb",
    "ng",
    "ne",
    "scale",
    "mode",
    "repeat",
    "arm",
    "affinity_mask",
    "ok",
    "ext_ok",
    "ext_a_ok",
    "ext_b_ok",
    "wall_ms",
    "native_ms",
    "iters",
    "status",
    "cost",
    "kkt",
    "pf",
    "ineq",
    "va_max_abs",
]

ABLATION_FIELDS = [
    "tier",
    "target_cpu",
    "case",
    "nb",
    "ng",
    "ne",
    "threads",
    "affinity_mask",
    "repeat",
    "ok",
    "ext_ok",
    "wall_ms",
    "setup_ms",
    "native_ms",
    "iters",
    "status",
    "cost",
    "kkt",
]

# Inline Julia worker identical to sota_worker_v91.jl, adding optional 7th arg `va_box` (0=novabox, 1=va in [-pi, pi])
# so 30000_goc can run BOTH novabox AND the v9 optimal-basin vabox config with identical external GC hooks.
JULIA_WORKER_SRC = r"""
using ExaModels, ExaModelsPower, MadNLP, Pardiso, CUDA, CUDSS, KernelAbstractions, AcceleratedKernels, SparseArrays, LinearAlgebra
BLAS.set_num_threads(1)

if haskey(ENV, "JULIA_HSL_LIBRARY_PATH")
    @eval MadNLP.HSL MA27_version() = v"1.0.0"
end

const CORE_CPU = ExaModelsPower.opf_recipe(; form = Polar())[1]
const CORE_GPU = CUDA.functional() ? ExaModelsPower.opf_recipe(; form = Polar(), backend = CUDABackend())[1] : nothing

function build_model(io, is_gpu::Bool, va_box::Bool)
    n, m, k, ref = read!(io, zeros(Int64, 4))
    a = read!(io, zeros(6, n))
    b = read!(io, zeros(8, m))
    e = read!(io, zeros(13, k))
    x = read!(io, zeros(2n + 2m + 4k))
    y = read!(io, zeros(1 + 7k + 2n))
    bus = [(; i, pd = a[1, i], qd = a[2, i], gs = a[3, i], bs = a[4, i]) for i = 1:n]
    gen = [(; i, bus = Int(b[1, i]), c = Tuple(b[6:8, i])) for i = 1:m]
    arc = [(; i, bus = Int(e[i <= k ? 1 : 2, mod1(i, k)])) for i = 1:2k]
    branch = [(; f_idx = i, t_idx = i + k, f_bus = Int(e[1, i]), t_bus = Int(e[2, i]),
        c1 = e[9, i], c2 = e[10, i], c3 = e[5, i], c4 = e[6, i], c5 = e[3, i], c6 = e[4, i],
        c7 = e[7, i], c8 = e[8, i], rate_a = e[11, i]) for i = 1:k]
    d = (; bus, gen, arc, branch, ref_buses = [ref], vmin = a[5, :], vmax = a[6, :],
        pmin = b[2, :], pmax = b[3, :], qmin = b[4, :], qmax = b[5, :], angmin = e[12, :], angmax = e[13, :],
        rate_a = fill(Inf, 2k), branch_ninf = fill(-Inf, k),
        va_start = x[1:n], vm_start = x[n+1:2n], pg_start = x[2n+1:2n+m], qg_start = x[2n+m+1:2n+2m],
        p_start = x[2n+2m+1:end-2k], q_start = x[end-2k+1:end])
    if !is_gpu
        nlp = ExaModel(CORE_CPU, d; prod = true)
        if va_box
            nlp.meta.lvar[1:n] .= -pi
            nlp.meta.uvar[1:n] .= pi
        end
        nlp.meta.y0 .= y
        return nlp
    else
        d_dev = ExaModelsPower.convert_data(d, CUDABackend())
        nlp = ExaModel(CORE_GPU, d_dev; prod = true)
        if va_box
            lvar_h = Array(nlp.meta.lvar)
            uvar_h = Array(nlp.meta.uvar)
            lvar_h[1:n] .= -pi
            uvar_h[1:n] .= pi
            copyto!(nlp.meta.lvar, lvar_h)
            copyto!(nlp.meta.uvar, uvar_h)
        end
        copyto!(nlp.meta.y0, y)
        return nlp
    end
end

function run_gc()
    GC.gc()
    if CUDA.functional()
        CUDA.reclaim()
        CUDA.synchronize()
        vram_free_mb = round(CUDA.free_memory() / 1e6; digits = 1)
    else
        vram_free_mb = -1.0
    end
    println("GC_OK ", vram_free_mb)
end

function run_solve(arm, warm, tol, max_iter, max_wall, bound_relax, va_box)
    is_gpu = startswith(arm, "cudss")
    if is_gpu
        CUDA.synchronize()
    end
    t0 = time_ns()
    nlp = open(io -> build_model(io, is_gpu, va_box), "input.bin")
    if is_gpu
        CUDA.synchronize()
    end
    t1 = time_ns()
    opts = if arm == "ma27"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.Ma27Solver)
    elseif arm == "ma27_qf"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.Ma27Solver, barrier = MadNLP.QualityFunctionUpdate())
    elseif arm == "cudss_cond"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.CUDSSSolver)
    elseif arm == "cudss_cond_mono"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.CUDSSSolver, barrier = MadNLP.MonotoneUpdate())
    else
        error("Unknown arm: $arm")
    end
    s = MadNLPSolver(nlp;
        print_level = MadNLP.ERROR,
        tol = tol,
        max_iter = max_iter,
        max_wall_time = max_wall,
        bound_relax_factor = bound_relax,
        bound_push = warm ? 1e-6 : 1e-2,
        bound_fac = warm ? 1e-6 : 1e-2,
        dual_initialized = warm,
        opts...,
    )
    if is_gpu
        CUDA.synchronize()
    end
    t2 = time_ns()
    r = MadNLP.solve!(s)
    if is_gpu
        CUDA.synchronize()
    end
    t3 = time_ns()
    k = MadNLP.get_kkt(s)
    backend_str = string(nameof(typeof(k)), "/", replace(MadNLP.introduce(k.linear_solver), r"\s+" => "_"))
    sol = Array(r.solution)
    mul = Array(r.multipliers)
    z = Array(r.multipliers_U) .- Array(r.multipliers_L)
    open("output.bin", "w") do io
        write(io, sol, mul, z)
    end
    vram_free_mb = is_gpu ? round(CUDA.free_memory() / 1e6; digits = 1) : -1.0
    println("DONE ", join((
        backend_str, r.status, r.iter, r.objective, r.primal_feas, r.dual_feas,
        (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6, r.counters.restoration_cnt, vram_free_mb,
    ), " "))
end

gpu_name = CUDA.functional() ? replace(CUDA.name(CUDA.device()), r"\s+" => "_") : "NO_GPU"
println("READY ", VERSION, " ", pkgversion(ExaModelsPower), " ", pkgversion(MadNLP), " CUDSS=", CUDSS.version(), " GPU=", gpu_name)
flush(stdout)

for line in eachline(stdin)
    cmd = strip(line)
    isempty(cmd) && continue
    cmd == "quit" && break
    try
        if cmd == "gc"
            run_gc()
        else
            parts = split(cmd)
            arm = parts[1]
            warm = parts[2] == "1"
            tol = length(parts) >= 3 ? parse(Float64, parts[3]) : 1e-8
            max_iter = length(parts) >= 4 ? parse(Int, parts[4]) : 350
            max_wall = length(parts) >= 5 ? parse(Float64, parts[5]) : 150.0
            bound_relax = length(parts) >= 6 ? parse(Float64, parts[6]) : 0.0
            va_box = length(parts) >= 7 ? (parts[7] == "1") : false
            run_solve(arm, warm, tol, max_iter, max_wall, bound_relax, va_box)
        end
    catch err
        msg = replace(sprint(showerror, err), r"[\r\n]+" => " ")
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        println("ERR ", msg)
    end
    flush(stdout)
end
"""


# ============================================================================
# Windows CPU Physical-Core Affinity Helpers
# ============================================================================
class _GROUP_AFFINITY(ct.Structure):
    _fields_ = [("Mask", ct.c_size_t), ("Group", ct.c_uint16), ("Reserved", ct.c_uint16 * 3)]


def query_physical_core_masks():
    """Return (mask_1t, mask_8t, per_core_first_logical) from Windows topology."""
    k32 = ct.windll.kernel32
    buf_len = ct.c_uint32(0)
    k32.GetLogicalProcessorInformationEx(0, None, ct.byref(buf_len))
    buf = (ct.c_ubyte * buf_len.value)()
    ok = k32.GetLogicalProcessorInformationEx(0, buf, ct.byref(buf_len))
    if not ok:
        # Safe fallback for 8C/16T Zen 5
        cores = [1 << (2 * i) for i in range(8)]
    else:
        off = 0
        cores = []
        while off < buf_len.value:
            rel = ct.c_uint32.from_buffer(buf, off).value
            sz = ct.c_uint32.from_buffer(buf, off + 4).value
            if rel == 0:
                ga = _GROUP_AFFINITY.from_buffer(buf, off + 32)
                cores.append(int(ga.Mask) & -int(ga.Mask))
            off += sz
    mask_1t = cores[-1]  # Pin 1T to highest physical core (away from Core 0 Windows DPCs/interrupts)
    mask_8t = 0
    for c in cores[:8]:
        mask_8t |= c
    return mask_1t, mask_8t, cores


ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000


def set_current_process_above_normal() -> None:
    k32 = ct.windll.kernel32
    k32.GetCurrentProcess.restype = ct.c_void_p
    k32.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
    k32.SetPriorityClass.restype = ct.c_int
    k32.SetPriorityClass(k32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS)


def set_subprocess_above_normal(proc: subprocess.Popen) -> None:
    k32 = ct.windll.kernel32
    k32.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
    k32.SetPriorityClass.restype = ct.c_int
    k32.SetPriorityClass(ct.c_void_p(int(proc._handle)), ABOVE_NORMAL_PRIORITY_CLASS)


def set_current_process_affinity(mask: int) -> None:
    k32 = ct.windll.kernel32
    k32.GetCurrentProcess.restype = ct.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
    k32.SetProcessAffinityMask.restype = ct.c_int
    handle = k32.GetCurrentProcess()
    rc = k32.SetProcessAffinityMask(handle, ct.c_size_t(mask))
    if rc == 0:
        raise OSError(f"SetProcessAffinityMask(current, {hex(mask)}) failed: {ct.get_last_error()}")


def set_subprocess_affinity(proc: subprocess.Popen, mask: int) -> None:
    k32 = ct.windll.kernel32
    k32.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
    k32.SetProcessAffinityMask.restype = ct.c_int
    handle = ct.c_void_p(int(proc._handle))
    rc = k32.SetProcessAffinityMask(handle, ct.c_size_t(mask))
    if rc == 0:
        raise OSError(f"SetProcessAffinityMask(pid={proc.pid}, {hex(mask)}) failed")


MASK_1T, MASK_8T, PHYS_CORES = query_physical_core_masks()


# ============================================================================
# External Float64 Verifiers (novabox: va_box_pi=False)
# ============================================================================
def load_external_verifiers_novabox(paths_map):
    """Load both independent float64 verifiers in memory with unbounded va (va_box_pi=False)."""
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
    src_a = replace_once(src_a, "bus|gen|branch|gencost", "bus|gen|branch|gencost|areas")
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
    ext_a = load_mod("ext_source_audit_final5", f1, src_a)
    ext_a.PINS = {p.name: spec for p, spec in paths_map.items()}

    def _loads_fresh(a, scale):
        ext_a.require(scale in (0.95, 0.97, 0.98, 1.0, 1.015, 1.02, 1.03), "unexpected load scale")
        return a.b[:, 2:4].T.ravel() / a.base * scale

    ext_a.loads = _loads_fresh

    f2 = R4 / "audit_neon/verifier.py"
    src_b = replace_once(
        f2.read_text(encoding="utf-8"),
        '"branch", "gencost"}',
        '"branch", "gencost", "areas"}',
    )
    ext_b = load_mod("ext_verifier_final5", f2, src_b)
    return ext_a, ext_b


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


# ============================================================================
# IPOPT + HSL MA27 & Julia MadNLP Workers
# ============================================================================
def load_ipopt_with_hsl():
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


def ipopt_config_for_case(stem: str):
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
    max_wall=120.0,
    max_iter=350,
):
    gc.collect()
    t0 = perf_counter()
    nb, ne, ng = int(grid.nb), int(grid.ne), int(grid.ng)
    rated = np.asarray(grid.has_rate_mask, dtype=bool)
    n_rated = int(rated.sum())
    n_var = 2 * nb + 2 * ng
    m_con = 2 * nb + 2 * n_rated + ne

    ends = np.ascontiguousarray(np.column_stack((grid.f_idx, grid.t_idx)), dtype=np.uintp)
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
    status_str = f"TIMEOUT_{int(round(max_wall))}S" if status == -5 else str(status)
    return pt, audit, dict(
        wall_ms=wall_ms,
        setup_ms=setup_ms,
        sym_ms=0.0,
        native_ms=native_ms,
        jl_tot_ms=wall_ms,
        sym_plus_solve_ms=native_ms,
        gap_ms=0.0,
        iters=int(iters.value),
        status=status_str,
        solver_ok=solver_ok,
        backend=f"IPOPT/HSL_MA27(sc={scaling},mu={mu_strategy})",
        vram_free_mb=-1.0,
    )


class SotaJuliaWorkerFinal:
    """Julia 1.12.7 worker supporting novabox + vabox and external GC hook."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.script = workdir / "worker_final5.jl"
        self.script.write_text(JULIA_WORKER_SRC, encoding="utf-8")
        self.log = (workdir / "sota_julia_final5.log").open("w", encoding="utf-8")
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
                str(self.script),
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
        raise RuntimeError(f"SotaJuliaWorkerFinal exited unexpectedly; see {self.workdir / 'sota_julia_final5.log'}")

    def cleanup(self) -> float:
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
        *,
        tol=1e-8,
        max_iter=350,
        max_wall=150.0,
        bound_relax=0.0,
        va_box=False,
        pre_gc=True,
    ):
        gc.collect()
        if pre_gc:
            self.cleanup()

        t0 = perf_counter()
        n, m, k = int(g.nb), int(g.ng), int(g.ne)
        p0 = start_fn(g, d)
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

        self.p.stdin.write(f"{jl_arm} 0 {tol} {max_iter} {max_wall} {bound_relax} {int(va_box)}\n")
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


def madnlp_config_for_case(arm: str, stem: str, start_mod):
    if arm == "madnlp_ma27_qf":
        if stem == "pglib_opf_case13659_pegase":
            return "ma27_qf", 1e-8, start_mod.flat_start, False, "Aug+QF+flat+novabox+t8"
        if stem == "pglib_opf_case78484_epigrids":
            return "ma27", 1e-8, start_mod._transformer_start, False, "Aug+mono+novabox+t8"
        return "ma27_qf", 1e-8, start_mod._transformer_start, False, "Aug+QF+novabox+t8"
    if arm == "madnlp_cudss_t8":
        if stem == "pglib_opf_case6495_rte":
            return "cudss_cond_mono", 1e-8, start_mod._transformer_start, False, "Cond+mono+novabox+t8"
        if stem == "pglib_opf_case78484_epigrids":
            return "cudss_cond_mono", 1e-8, start_mod.flat_start, False, "Cond+mono+flat+novabox+t8"
        return "cudss_cond", 1e-8, start_mod._transformer_start, False, "Cond+QF+novabox+t8"
    if arm == "madnlp_cudss_t8_vabox":
        # Earlier v9 default cuDSS config on 30000_goc (va in [-pi, pi] box -> global optimum $1,142,331.73)
        return "cudss_cond", 1e-8, start_mod._transformer_start, True, "Cond+QF+vabox_pi+t8"
    raise ValueError(f"Unknown MadNLP arm: {arm}")


# ============================================================================
# Task 1: 5-Repeat Pinned Interleaved Flagship SOTA
# ============================================================================
def run_flagship_5rep(repeats: int = 5, cases=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "flagship_5rep.csv"
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    run_id = "final5_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target_cases = cases or FLAGSHIP_6

    manifest = json.loads((SRC_V9 / "corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in target_cases}
    ext_a, ext_b = load_external_verifiers_novabox(paths_map)

    # IMPORTANT: Pin to 8 physical cores FIRST before loading/warming v9.1 so GLOBAL_POOL initializes with 8 threads!
    set_current_process_above_normal()
    set_current_process_affinity(MASK_8T)
    os.environ["OPF_THREADS"] = "8"
    v91_solver, v91_mat = load_solver_pkg("v91_pkg", SRC_V9, SRC_V9 / "build")
    v91_audit = sys.modules["v91_pkg.audit"]
    v91_start = sys.modules["v91_pkg.start"]

    # Warm up v9.1 8T pool + 1T path
    w1_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    w1g, w1b, w1d, _ = v91_mat.convert(w1_raw)
    v91_solver.Solver(w1g, w1b).solve(w1d)
    set_current_process_affinity(MASK_1T)
    os.environ["OPF_THREADS"] = "1"
    v91_solver.Solver(w1g, w1b).solve(w1d)
    set_current_process_affinity(MASK_8T)

    lib_ip, ipopt_dll, _cookies = load_ipopt_with_hsl()

    print(
        f"[Flagship 5-Rep Pinned Interleaved] MASK_1T={hex(MASK_1T)} MASK_8T={hex(MASK_8T)} "
        f"repeats={repeats} cases={len(target_cases)}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="final5_jl_") as tmpdir:
        jl = SotaJuliaWorkerFinal(Path(tmpdir))
        try:
            print(f"Julia worker: {jl.info}", flush=True)
            set_subprocess_above_normal(jl.p)
            set_subprocess_affinity(jl.p, MASK_8T)

            # Global JIT warmup (untimed)
            w2_raw = (CASES_DIR / "pglib_opf_case2000_goc.m").read_bytes()
            w2g, w2b, w2d, _ = v91_mat.convert(w2_raw)
            for warm_arm, vbx in (
                ("ma27_qf", False),
                ("ma27", False),
                ("cudss_cond", False),
                ("cudss_cond", True),
                ("cudss_cond_mono", False),
            ):
                _, au_w, info_w = jl.solve(
                    warm_arm, w1g, w1b, w1d, v91_start._transformer_start, v91_audit.verify, v91_start.Point,
                    tol=1e-8, max_iter=150, max_wall=45.0, va_box=vbx, pre_gc=True,
                )
                print(
                    f"  JIT warmup 118 {warm_arm:16s} vabox={int(vbx)}: ok={int(au_w.get('ok', False))} "
                    f"jl_tot={info_w['jl_tot_ms']:7.1f}ms st={info_w['status']}",
                    flush=True,
                )
            for warm_arm, vbx in (("cudss_cond", False), ("cudss_cond", True), ("cudss_cond_mono", False)):
                _, au_w, info_w = jl.solve(
                    warm_arm, w2g, w2b, w2d, v91_start._transformer_start, v91_audit.verify, v91_start.Point,
                    tol=1e-8, max_iter=150, max_wall=45.0, va_box=vbx, pre_gc=True,
                )
                print(
                    f"  GPU warmup 2k  {warm_arm:16s} vabox={int(vbx)}: ok={int(au_w.get('ok', False))} "
                    f"jl_tot={info_w['jl_tot_ms']:7.1f}ms vram={info_w['vram_free_mb']}MB",
                    flush=True,
                )

            with out_csv.open("w", newline="", encoding="utf-8") as fout:
                writer = csv.DictWriter(fout, fieldnames=FLAGSHIP_FIELDS)
                writer.writeheader()
                fout.flush()

                for ci, stem in enumerate(target_cases):
                    p, spec = by_stem[stem]
                    g, bounds, dem, _ = v91_mat.convert(p.read_bytes())
                    grid_a = ext_a.load(p)
                    peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
                    mw = 180.0 if g.nb >= 70000 else (120.0 if g.nb >= 20000 else 60.0)
                    mi = 350

                    arms = ["v91_8t", "v91_1t", "ipopt_ma27", "madnlp_ma27_qf", "madnlp_cudss_t8"]
                    if stem == "pglib_opf_case30000_goc":
                        arms.append("madnlp_cudss_t8_vabox")

                    # Per-grid untimed cuDSS plan-cache warmup (both novabox and vabox for 30k)
                    set_subprocess_affinity(jl.p, MASK_8T)
                    for warm_cu in (["madnlp_cudss_t8", "madnlp_cudss_t8_vabox"] if stem == "pglib_opf_case30000_goc" else ["madnlp_cudss_t8"]):
                        jl_wa, wtol, wst, wvbx, _ = madnlp_config_for_case(warm_cu, stem, v91_start)
                        _, _, winfo = jl.solve(
                            jl_wa, g, bounds, dem, wst, v91_audit.verify, v91_start.Point,
                            tol=wtol, max_iter=mi, max_wall=mw, va_box=wvbx, pre_gc=True,
                        )
                        jl.cleanup()
                        print(
                            f"\n[Flagship {ci + 1}/{len(target_cases)}] {stem} (nb={g.nb}, ng={g.ng}, ne={g.ne}) "
                            f"| {warm_cu} warmup: {winfo['jl_tot_ms']:.1f}ms ({winfo['status']})",
                            flush=True,
                        )

                    for rep in range(repeats):
                        shift = (ci + rep) % len(arms)
                        order = arms[shift:] + arms[:shift]
                        if rep % 2 == 1:
                            order = list(reversed(order))
                        print(f"  rep={rep}/{repeats - 1} order={order}", flush=True)

                        for arm in order:
                            if arm == "v91_8t":
                                mask_used = MASK_8T
                                set_current_process_affinity(mask_used)
                                os.environ["OPF_THREADS"] = "8"
                                gc.collect()
                                t0 = perf_counter()
                                pt, au, tr = v91_solver.Solver(g, bounds).solve(dem)
                                wall_ms = (perf_counter() - t0) * 1000.0
                                nat_ms = sum(h["solve_ms"] for h in tr)
                                iters = sum(h["it"] for h in tr)
                                status = "+".join(h["method"] + str(h["it"]) for h in tr)
                                info = dict(
                                    wall_ms=wall_ms, setup_ms=max(0.0, wall_ms - nat_ms), sym_ms=0.0,
                                    native_ms=nat_ms, jl_tot_ms=wall_ms, sym_plus_solve_ms=wall_ms,
                                    gap_ms=0.0, iters=iters, status=status,
                                    solver_ok=int(pt is not None), backend="v91_8t", vram_free_mb=-1.0,
                                )
                                cfg_desc = "novabox+tol1e-6+8phys"
                            elif arm == "v91_1t":
                                mask_used = MASK_1T
                                set_current_process_affinity(mask_used)
                                os.environ["OPF_THREADS"] = "1"
                                gc.collect()
                                t0 = perf_counter()
                                pt, au, tr = v91_solver.Solver(g, bounds).solve(dem)
                                wall_ms = (perf_counter() - t0) * 1000.0
                                nat_ms = sum(h["solve_ms"] for h in tr)
                                iters = sum(h["it"] for h in tr)
                                status = "+".join(h["method"] + str(h["it"]) for h in tr)
                                info = dict(
                                    wall_ms=wall_ms, setup_ms=max(0.0, wall_ms - nat_ms), sym_ms=0.0,
                                    native_ms=nat_ms, jl_tot_ms=wall_ms, sym_plus_solve_ms=wall_ms,
                                    gap_ms=0.0, iters=iters, status=status,
                                    solver_ok=int(pt is not None), backend="v91_1t", vram_free_mb=-1.0,
                                )
                                cfg_desc = "novabox+tol1e-6+1phys"
                            elif arm == "ipopt_ma27":
                                mask_used = MASK_1T
                                set_current_process_affinity(mask_used)
                                cfg = ipopt_config_for_case(stem)
                                pt, au, info = solve_ipopt_ma27_clean(
                                    lib_ip, ipopt_dll, g, bounds, dem,
                                    v91_start._transformer_start, v91_audit.verify, v91_start.Point,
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
                                jl_arm, tol, st_fn, vbx, cfg_desc = madnlp_config_for_case(arm, stem, v91_start)
                                if arm == "madnlp_ma27_qf":
                                    mask_used = MASK_1T
                                    set_subprocess_affinity(jl.p, MASK_1T)
                                    # Keep Python IPC on an adjacent physical core so it does not compete with MA27
                                    set_current_process_affinity(PHYS_CORES[-2] if len(PHYS_CORES) > 1 else MASK_1T)
                                else:
                                    mask_used = MASK_8T
                                    set_subprocess_affinity(jl.p, MASK_8T)
                                    set_current_process_affinity(MASK_8T)
                                pt, au, info = jl.solve(
                                    jl_arm, g, bounds, dem, st_fn, v91_audit.verify, v91_start.Point,
                                    tol=tol, max_iter=mi, max_wall=mw, bound_relax=0.0, va_box=vbx, pre_gc=True,
                                )

                            # Verify externally on full 8 cores (untimed)
                            set_current_process_affinity(MASK_8T)
                            ext_ok, ext_a_ok, ext_b_ok, cost_out, kkt_out, pf_out, ineq_out, angv_out, va_max_abs = (
                                dual_ext_verify_novabox(ext_a, ext_b, grid_a, peer_b, g, dem, 1.0, pt, au)
                                if pt is not None
                                else (False, False, False, "", "", "", "", "", "")
                            )
                            ok = int(pt is not None and bool(au.get("ok", False)) and ext_ok)
                            row = dict(
                                run_id=run_id,
                                suite="flagship_5rep",
                                case=stem,
                                nb=int(g.nb),
                                ng=int(g.ng),
                                ne=int(g.ne),
                                scale=1.0,
                                mode="cold",
                                repeat=int(rep),
                                arm=arm,
                                config=cfg_desc,
                                backend=info.get("backend", arm),
                                affinity_mask=hex(mask_used),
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
                            writer.writerow(row)
                            fout.flush()
                            kkt_s = f"{kkt_out:.2e}" if isinstance(kkt_out, float) else "NA"
                            cost_s = f"{cost_out:.2f}" if isinstance(cost_out, float) else "NA"
                            print(
                                f"    {arm:21s} ({hex(mask_used):>6s}): ok={ok} ext={int(ext_ok)} "
                                f"wall={row['wall_ms']:9.1f}ms jl_tot={row['jl_tot_ms']:9.1f}ms "
                                f"it={row['iters']:3d} st={row['status']} kkt={kkt_s} cost={cost_s}",
                                flush=True,
                            )
        finally:
            jl.close()
            set_current_process_affinity(MASK_8T)
    print(f"\nSaved flagship 5-repeat CSV -> {out_csv}", flush=True)


# ============================================================================
# Task 2: Fresh v9.1 French RTE N-1 Screening (1888_rte & 6495_rte top 100)
# ============================================================================
_N1_WORKER_STATE = {}


def _branch_loading_ratios(g, p):
    n = g.nb
    v = p.x[:n] * np.exp(1j * p.x[n : 2 * n])
    a, b = v[g.f_idx], v[g.t_idx]
    s_f = a * ((g.Gff + 1j * g.Bff) * a + (g.Gft + 1j * g.Bft) * b).conj()
    s_t = b * ((g.Gtf + 1j * g.Btf) * a + (g.Gtt + 1j * g.Btt) * b).conj()
    s_max = np.maximum(np.abs(s_f), np.abs(s_t))
    return s_max / np.where(g.has_rate_mask, g.rate_a, np.inf)


def _make_outage_grid(g, bounds, cut):
    mask = np.ones(g.ne, dtype=bool)
    mask[cut] = False
    edge_fields = (
        "f_idx", "t_idx", "r_pu", "x_pu", "b_pu", "tap_ratio", "shift_rad",
        "rate_a", "rate_a_sq", "has_rate_mask",
        "Gff", "Bff", "Gft", "Bft", "Gtf", "Btf", "Gtt", "Btt",
    )
    d = dict(vars(g))
    d["ne"] = g.ne - 1
    for k in edge_fields:
        d[k] = getattr(g, k)[mask].copy()
    return SimpleNamespace(**d), bounds[mask].copy()


def _remap_anchor(point_cls, anchor, g, cut):
    mask = g.has_rate_mask
    mu = np.zeros((2, g.ne), dtype=np.float64)
    mu[:, mask] = anchor.lam_g[2 * g.nb :].reshape(2, -1)
    keep = mask.copy()
    keep[cut] = False
    q = point_cls(
        anchor.x.copy(),
        np.r_[anchor.lam_g[: 2 * g.nb], mu[:, keep].flatten()],
        anchor.lam_x.copy(),
    )
    q.angle = np.delete(anchor.angle, cut)
    return q


def _build_n1_matpower_bytes(raw_bytes: bytes, active_branch_row_idx: int) -> bytes:
    text = raw_bytes.decode("utf-8-sig", errors="surrogateescape")
    m = re.search(r"(mpc\.branch\s*=\s*\[)(.*?)(\]\s*;)", text, flags=re.DOTALL)
    assert m is not None, "mpc.branch not found"
    prefix, body, suffix = text[: m.start(2)], m.group(2), text[m.end(2) :]
    lines = body.splitlines(keepends=True)
    row_i = 0
    replaced = False
    for idx, line in enumerate(lines):
        code = line.split("%", 1)[0].strip()
        if not code:
            continue
        if row_i == active_branch_row_idx:
            semi = ";" if ";" in code else ""
            comment = ("%" + line.split("%", 1)[1]) if "%" in line else ("\n" if line.endswith("\n") else "")
            tokens = code.replace(";", "").replace(",", " ").split()
            assert len(tokens) == 13 and tokens[10] in ("1", "1.0"), f"Unexpected branch row: {tokens}"
            tokens[10] = "0"
            lines[idx] = "\t" + "\t".join(tokens) + semi + (" " + comment if comment.startswith("%") else comment)
            replaced = True
            break
        row_i += 1
    assert replaced, f"Branch row {active_branch_row_idx} not found"
    return (prefix + "".join(lines) + suffix).encode("utf-8")


def _n1_worker_init(grid, bounds, demand, anchor_x, anchor_lam_g, anchor_lam_x, anchor_angle, mask_8t):
    set_current_process_above_normal()
    set_current_process_affinity(mask_8t)
    os.environ["OPF_THREADS"] = "1"
    os.environ["OPF_BUILD"] = str(SRC_V9 / "build")
    sys.path.insert(0, str(SRC_V9))
    from native_opf.solver import Solver
    from native_opf.start import Point

    anc = Point(anchor_x, anchor_lam_g, anchor_lam_x)
    anc.angle = anchor_angle
    _N1_WORKER_STATE.update(grid=grid, bounds=bounds, demand=demand, anchor=anc, Solver=Solver, Point=Point)


def _n1_worker_ping(_):
    return 1


def _n1_worker_solve_cut(cut: int):
    g = _N1_WORKER_STATE["grid"]
    b = _N1_WORKER_STATE["bounds"]
    d = _N1_WORKER_STATE["demand"]
    anc = _N1_WORKER_STATE["anchor"]
    Solver = _N1_WORKER_STATE["Solver"]
    Point = _N1_WORKER_STATE["Point"]

    t0 = perf_counter()
    g_c, b_c = _make_outage_grid(g, b, cut)
    anc_c = _remap_anchor(Point, anc, g, cut)
    pt, au, path = Solver(g_c, b_c, anc_c, d).solve(d)
    ms = (perf_counter() - t0) * 1000.0
    if pt is None:
        return dict(
            cut=cut, ok=0, ms=ms, cost=float("nan"), kkt=float("nan"),
            path="+".join(x["method"] + str(x["it"]) for x in path),
            x=None, lam_g=None, lam_x=None, angle=None,
        )
    return dict(
        cut=cut, ok=int(au["ok"]), ms=ms, cost=float(au["cost"]), kkt=float(au["kkt"]),
        path="+".join(x["method"] + str(x["it"]) for x in path),
        x=pt.x, lam_g=pt.lam_g, lam_x=pt.lam_x, angle=pt.angle,
    )


def _screen_one_rte_grid(stem: str, n_cont: int, workers: int, v91_solver, v91_mat):
    manifest = json.loads((SRC_V9 / "corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    case_path, spec = by_stem[stem]
    raw = case_path.read_bytes()

    g, bounds, demand, meta = v91_mat.convert(raw)
    lib = v91_solver._library()

    # 1. Solve N-0 base case (1T pinned to 1 physical core, matching demo_rte_n1.py)
    set_current_process_affinity(MASK_1T)
    os.environ["OPF_THREADS"] = "1"
    gc.collect()
    t_base0 = perf_counter()
    base_pt, base_au, base_path = v91_solver.Solver(g, bounds).solve(demand)
    base_ms = (perf_counter() - t_base0) * 1000.0
    assert base_pt is not None and base_au["ok"], f"{stem} base case failed!"

    # 2. Rank non-bridging thermally rated lines by base-case loading
    t_rank0 = perf_counter()
    ratios = _branch_loading_ratios(g, base_pt)
    cand_order = np.argsort(-ratios, kind="stable")
    all_edges = np.ascontiguousarray(np.column_stack((g.f_idx, g.t_idx)), dtype=np.uintp)
    selected = []
    for e in cand_order:
        e = int(e)
        if not g.has_rate_mask[e]:
            continue
        sub_edges = np.ascontiguousarray(np.delete(all_edges, e, axis=0), dtype=np.uintp)
        if int(lib.connected_components(g.nb, g.ne - 1, sub_edges)) == 1:
            selected.append((e, float(ratios[e])))
            if len(selected) >= n_cont:
                break
    rank_ms = (perf_counter() - t_rank0) * 1000.0
    cuts = [e for e, _ in selected]
    load_map = {e: r for e, r in selected}

    # 3. Parallel N-1 screening across 8 physical cores (8 workers x 1T)
    set_current_process_affinity(MASK_8T)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_n1_worker_init,
        initargs=(g, bounds, demand, base_pt.x, base_pt.lam_g, base_pt.lam_x, base_pt.angle, MASK_8T),
    ) as pool:
        list(pool.map(_n1_worker_ping, range(workers)))
        gc.collect()
        t_par0 = perf_counter()
        results = list(pool.map(_n1_worker_solve_cut, cuts))
        par_wall_ms = (perf_counter() - t_par0) * 1000.0

    # 4. Dual external float64 KKT verification (va_box_pi=False) on base case + EVERY converged contingency
    ext_a, ext_b = load_external_verifiers_novabox({case_path: spec})
    grid_a0 = ext_a.load(case_path)
    peer_b0 = ext_b.parse_pglib_m(case_path, expected_git_sha=spec["sha"])
    mapping = ext_b.MappingSpec(va_box_pi=False, cost_scale=float(g.cost_scale))
    ra0 = ext_a.verify(grid_a0, 1.0, base_pt.x, base_pt.lam_g, base_pt.lam_x, base_pt.angle, g.cost_scale, demand=demand, cost=base_au["cost"])
    rb0 = ext_b.verify_dispatch(
        peer_b0, x=base_pt.x, lam_g=base_pt.lam_g, lam_x=base_pt.lam_x, angle=base_pt.angle,
        load_scale=1.0, demand=demand, mapping=mapping, reported_cost=base_au["cost"],
    )
    assert ra0["ok"] and rb0["ok"], f"Base case external KKT failed on {stem}: a={ra0} b={rb0}"

    branch_rows = meta["branch_rows"]
    ext_verified = 0
    ext_failed = 0
    rows_out = []
    with tempfile.TemporaryDirectory(prefix="n1_v91_verify_") as tmpd:
        tmp_dir = Path(tmpd)
        for res in results:
            cut = res["cut"]
            ext_ok = 0
            if res["ok"]:
                n1_bytes = _build_n1_matpower_bytes(raw, int(branch_rows[cut]))
                sha1 = hashlib.sha1(f"blob {len(n1_bytes)}\0".encode() + n1_bytes).hexdigest()
                n1_path = tmp_dir / f"{stem}.m"
                n1_path.write_bytes(n1_bytes)
                ext_a.PINS[n1_path.name] = {"sha": sha1, "size": len(n1_bytes)}
                ga = ext_a.load(n1_path)
                pb = ext_b.parse_pglib_m(n1_path, expected_git_sha=sha1)
                ra = ext_a.verify(ga, 1.0, res["x"], res["lam_g"], res["lam_x"], res["angle"], g.cost_scale, demand=demand, cost=res["cost"])
                rb = ext_b.verify_dispatch(
                    pb, x=res["x"], lam_g=res["lam_g"], lam_x=res["lam_x"], angle=res["angle"],
                    load_scale=1.0, demand=demand, mapping=mapping, reported_cost=res["cost"],
                )
                n1_path.unlink(missing_ok=True)
                if ra["ok"] and rb["ok"]:
                    ext_ok = 1
                    ext_verified += 1
                else:
                    ext_failed += 1
                    print(f"  EXT FAIL {stem} cut={cut}: a={ra} b={rb}", flush=True)
            rows_out.append(dict(
                case=stem,
                nb=g.nb,
                ne=g.ne,
                cut=cut,
                orig_branch_row=int(branch_rows[cut]),
                base_loading=round(load_map[cut], 5),
                ok=res["ok"],
                ext_ok=ext_ok,
                solve_ms=round(res["ms"], 2),
                cost=round(res["cost"], 4) if res["ok"] else "",
                dcost_vs_base_pct=round(100.0 * (res["cost"] - base_au["cost"]) / abs(base_au["cost"]), 5) if res["ok"] else "",
                kkt=f"{res['kkt']:.3e}" if res["ok"] else "",
                path=res["path"],
                base_ms=round(base_ms, 2),
                rank_ms=round(rank_ms, 2),
                par_wall_ms=round(par_wall_ms, 2),
                total_wall_ms=round(base_ms + rank_ms + par_wall_ms, 2),
            ))

    conv = sum(r["ok"] for r in rows_out)
    sum_ms = sum(r["solve_ms"] for r in rows_out)
    ok_ms = [r["solve_ms"] for r in rows_out if r["ok"]]
    warm_hits = sum(1 for r in rows_out if r["ok"] and r["path"].startswith("warm") and "+" not in r["path"])
    total_wall_ms = base_ms + rank_ms + par_wall_ms
    tps_screen = len(cuts) / (par_wall_ms / 1000.0)
    tps_total = len(cuts) / (total_wall_ms / 1000.0)
    max_kkt = max(float(r["kkt"]) for r in rows_out if r["ok"]) if conv else float("nan")
    max_dc = max(float(r["dcost_vs_base_pct"]) for r in rows_out if r["ok"]) if conv else float("nan")

    print(
        f"\n=== v9.1 N-1 AC-SCOPF SCREENING: {stem} (nb={g.nb}, ne={g.ne}, K={len(cuts)}, workers={workers}) ===\n"
        f"  Base N-0 solve      : {base_ms:.1f} ms (cost={base_au['cost']:.2f}, kkt={base_au['kkt']:.2e})\n"
        f"  Bridge-free ranking : {rank_ms:.1f} ms\n"
        f"  Parallel screening  : {par_wall_ms / 1000.0:.3f} s wall ({sum_ms / 1000.0:.2f} s CPU sum, {sum_ms / par_wall_ms:.2f}x scaling)\n"
        f"  End-to-end (N0+N1)  : {total_wall_ms / 1000.0:.3f} s\n"
        f"  Throughput          : {tps_screen:.1f} cont/s (screen) | {tps_total:.1f} cont/s (end-to-end)\n"
        f"  Converged / DualExt : {conv}/{len(cuts)} converged | {ext_verified}/{conv} dual external KKT PASS ({ext_failed} failures)\n"
        f"  Warm-only hits      : {warm_hits}/{conv} | per-cont med={np.median(ok_ms):.1f} ms p95={np.percentile(ok_ms, 95):.1f} ms max={max(ok_ms):.1f} ms\n"
        f"  Max ext-verif KKT   : {max_kkt:.2e} | Max redispatch delta: {max_dc:+.4f}%",
        flush=True,
    )
    return rows_out


def run_n1_v91(workers: int = 8):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "rte_n1_v91.csv"
    set_current_process_above_normal()
    set_current_process_affinity(MASK_8T)
    os.environ["OPF_THREADS"] = "1"
    v91_solver, v91_mat = load_solver_pkg("v91_pkg", SRC_V9, SRC_V9 / "build")
    # Warmup DLL
    w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    wg, wb, wd, _ = v91_mat.convert(w_raw)
    v91_solver.Solver(wg, wb).solve(wd)

    all_rows = []
    for stem, k in (("pglib_opf_case1888_rte", 100), ("pglib_opf_case6495_rte", 100)):
        all_rows.extend(_screen_one_rte_grid(stem, k, workers, v91_solver, v91_mat))

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} rows -> {out_csv}", flush=True)


# ============================================================================
# Task 3: Fresh v9.1 Out-of-Panel AUDIT_14
# ============================================================================
def run_unseen14_v91():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "unseen14_v91.csv"
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    manifest = json.loads((SRC_V9 / "corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in AUDIT_14}
    ext_a, ext_b = load_external_verifiers_novabox(paths_map)

    set_current_process_above_normal()
    set_current_process_affinity(MASK_8T)
    os.environ["OPF_THREADS"] = "8"
    v91_solver, v91_mat = load_solver_pkg("v91_pkg", SRC_V9, SRC_V9 / "build")

    # Warmup 8T then 1T
    w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    wg, wb, wd, _ = v91_mat.convert(w_raw)
    v91_solver.Solver(wg, wb).solve(wd)
    set_current_process_affinity(MASK_1T)
    os.environ["OPF_THREADS"] = "1"
    v91_solver.Solver(wg, wb).solve(wd)
    set_current_process_affinity(MASK_8T)

    arms = ["v91_1t", "v91_8t"]
    all_rows = []
    with out_csv.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=UNSEEN_FIELDS)
        writer.writeheader()
        fout.flush()

        for ci, stem in enumerate(AUDIT_14):
            p, spec = by_stem[stem]
            g, bounds, d_nom, _ = v91_mat.convert(p.read_bytes())
            d_seed = d_nom * 0.95
            grid_a = ext_a.load(p)
            peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])

            seeds = {}
            seed_order = arms if (ci % 2 == 0) else list(reversed(arms))
            for arm in seed_order:
                mask_used = MASK_1T if arm == "v91_1t" else MASK_8T
                set_current_process_affinity(mask_used)
                os.environ["OPF_THREADS"] = "1" if arm == "v91_1t" else "8"
                gc.collect()
                t0 = perf_counter()
                pt, au, tr = v91_solver.Solver(g, bounds).solve(d_seed)
                wms = (perf_counter() - t0) * 1000.0
                nms = sum(h["solve_ms"] for h in tr)
                it = sum(h["it"] for h in tr)
                st = "+".join(h["method"] + str(h["it"]) for h in tr)
                set_current_process_affinity(MASK_8T)
                ext_ok, ext_a_ok, ext_b_ok, cost_out, kkt_out, pf_out, ineq_out, _, va_max_abs = (
                    dual_ext_verify_novabox(ext_a, ext_b, grid_a, peer_b, g, d_seed, 0.95, pt, au)
                    if pt is not None
                    else (False, False, False, "", "", "", "", "", "")
                )
                ok = int(pt is not None and bool(au.get("ok", False)) and ext_ok)
                seeds[arm] = pt if ok else None
                row = dict(
                    case=stem, nb=g.nb, ng=g.ng, ne=g.ne, scale=0.95, mode="seed", repeat=0, arm=arm,
                    affinity_mask=hex(mask_used), ok=ok, ext_ok=int(ext_ok), ext_a_ok=int(ext_a_ok), ext_b_ok=int(ext_b_ok),
                    wall_ms=round(wms, 4), native_ms=round(nms, 4), iters=it, status=st,
                    cost=cost_out, kkt=kkt_out, pf=pf_out, ineq=ineq_out,
                    va_max_abs=round(va_max_abs, 6) if isinstance(va_max_abs, float) else "",
                )
                writer.writerow(row)
                all_rows.append(row)
            fout.flush()
            print(
                f"[AUDIT_14 {ci + 1:2d}/14] {stem:30s} nb={g.nb:5d} seeds: "
                + " ".join(f"{a}={'OK' if seeds[a] is not None else 'NO'}" for a in arms),
                flush=True,
            )

            for rep in (0, 1):
                for si, scale in enumerate((0.97, 1.02)):
                    for mi, mode in enumerate(("cold", "warm")):
                        order = arms if ((ci + si + mi + rep) % 2 == 0) else list(reversed(arms))
                        parts = []
                        for arm in order:
                            dem = d_nom * scale
                            anchor = seeds[arm] if mode == "warm" else None
                            mask_used = MASK_1T if arm == "v91_1t" else MASK_8T
                            set_current_process_affinity(mask_used)
                            os.environ["OPF_THREADS"] = "1" if arm == "v91_1t" else "8"
                            gc.collect()
                            t0 = perf_counter()
                            pt, au, tr = v91_solver.Solver(g, bounds, anchor, d_seed if anchor is not None else None).solve(dem)
                            wms = (perf_counter() - t0) * 1000.0
                            nms = sum(h["solve_ms"] for h in tr)
                            it = sum(h["it"] for h in tr)
                            st = "+".join(h["method"] + str(h["it"]) for h in tr)
                            set_current_process_affinity(MASK_8T)
                            ext_ok, ext_a_ok, ext_b_ok, cost_out, kkt_out, pf_out, ineq_out, _, va_max_abs = (
                                dual_ext_verify_novabox(ext_a, ext_b, grid_a, peer_b, g, dem, scale, pt, au)
                                if pt is not None
                                else (False, False, False, "", "", "", "", "", "")
                            )
                            ok = int(pt is not None and bool(au.get("ok", False)) and ext_ok)
                            row = dict(
                                case=stem, nb=g.nb, ng=g.ng, ne=g.ne, scale=scale, mode=mode, repeat=rep, arm=arm,
                                affinity_mask=hex(mask_used), ok=ok, ext_ok=int(ext_ok), ext_a_ok=int(ext_a_ok), ext_b_ok=int(ext_b_ok),
                                wall_ms=round(wms, 4), native_ms=round(nms, 4), iters=it, status=st,
                                cost=cost_out, kkt=kkt_out, pf=pf_out, ineq=ineq_out,
                                va_max_abs=round(va_max_abs, 6) if isinstance(va_max_abs, float) else "",
                            )
                            writer.writerow(row)
                            all_rows.append(row)
                            parts.append(f"{arm}:{wms:.1f}ms({'OK' if ok else 'NO'})")
                        fout.flush()
                        print(f"    rep{rep} @{scale:4.2f} {mode:4s} | " + " | ".join(parts), flush=True)

    set_current_process_affinity(MASK_8T)
    print(f"\nSaved {len(all_rows)} AUDIT_14 rows -> {out_csv}", flush=True)


# ============================================================================
# Task 4: Controlled ISA Ablations (native AVX-512 vs x86-64-v3 AVX2 vs x86-64 scalar)
# ============================================================================
def _ablation_worker_main(tier: str, target_cpu: str, build_dir: Path, out_json: Path, repeats: int):
    os.environ["OPF_TARGET_CPU"] = target_cpu
    os.environ["OPF_BUILD"] = str(build_dir)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    manifest = json.loads((SRC_V9 / "corpus.json").read_bytes())
    by_stem = {Path(r["path"]).stem: (CASES_DIR / r["path"], r) for r in manifest["files"]}
    paths_map = {by_stem[s][0]: by_stem[s][1] for s in ABLATION_4}
    ext_a, ext_b = load_external_verifiers_novabox(paths_map)

    set_current_process_above_normal()
    set_current_process_affinity(MASK_8T)
    os.environ["OPF_THREADS"] = "8"
    v91_solver, v91_mat = load_solver_pkg(f"v91_abl_{tier}", SRC_V9, build_dir)

    # Warmup 8T and 1T
    w_raw = (CASES_DIR / "sad/pglib_opf_case118_ieee__sad.m").read_bytes()
    wg, wb, wd, _ = v91_mat.convert(w_raw)
    v91_solver.Solver(wg, wb).solve(wd)
    set_current_process_affinity(MASK_1T)
    os.environ["OPF_THREADS"] = "1"
    v91_solver.Solver(wg, wb).solve(wd)
    set_current_process_affinity(MASK_8T)

    rows = []
    for ci, stem in enumerate(ABLATION_4):
        p, spec = by_stem[stem]
        g, bounds, dem, _ = v91_mat.convert(p.read_bytes())
        grid_a = ext_a.load(p)
        peer_b = ext_b.parse_pglib_m(p, expected_git_sha=spec["sha"])
        for rep in range(repeats):
            t_order = (1, 8) if ((ci + rep) % 2 == 0) else (8, 1)
            for th in t_order:
                mask_used = MASK_1T if th == 1 else MASK_8T
                set_current_process_affinity(mask_used)
                os.environ["OPF_THREADS"] = str(th)
                gc.collect()
                t0 = perf_counter()
                pt, au, tr = v91_solver.Solver(g, bounds).solve(dem)
                wall_ms = (perf_counter() - t0) * 1000.0
                nat_ms = sum(h["solve_ms"] for h in tr)
                iters = sum(h["it"] for h in tr)
                status = "+".join(h["method"] + str(h["it"]) for h in tr)
                set_current_process_affinity(MASK_8T)
                ext_ok, _, _, cost_out, kkt_out, _, _, _, _ = (
                    dual_ext_verify_novabox(ext_a, ext_b, grid_a, peer_b, g, dem, 1.0, pt, au)
                    if pt is not None
                    else (False, False, False, "", "", "", "", "", "")
                )
                ok = int(pt is not None and bool(au.get("ok", False)) and ext_ok)
                row = dict(
                    tier=tier,
                    target_cpu=target_cpu,
                    case=stem,
                    nb=int(g.nb),
                    ng=int(g.ng),
                    ne=int(g.ne),
                    threads=th,
                    affinity_mask=hex(mask_used),
                    repeat=rep,
                    ok=ok,
                    ext_ok=int(ext_ok),
                    wall_ms=round(wall_ms, 4),
                    setup_ms=round(max(0.0, wall_ms - nat_ms), 4),
                    native_ms=round(nat_ms, 4),
                    iters=iters,
                    status=status,
                    cost=cost_out,
                    kkt=kkt_out,
                )
                rows.append(row)
                print(
                    f"  [Ablation {tier:9s} {th}T] {stem:28s} rep={rep}: "
                    f"ok={ok} wall={wall_ms:8.1f}ms solve={nat_ms:8.1f}ms it={iters}",
                    flush=True,
                )
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run_ablations_v91(repeats: int = 5):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "ablations_v91.csv"
    tiers = [
        ("avx512", "native"),
        ("avx2", "x86-64-v3"),
        ("scalar", "x86-64"),
    ]
    all_rows = []
    if TMP_ABL.exists():
        shutil.rmtree(TMP_ABL)
    TMP_ABL.mkdir(parents=True, exist_ok=True)

    try:
        for tier, target_cpu in tiers:
            bdir = TMP_ABL / tier
            bdir.mkdir(parents=True, exist_ok=True)
            print(f"\n[Ablations] Compiling solver.rs for tier={tier} (-Ctarget-cpu={target_cpu})...", flush=True)
            env = os.environ.copy()
            env["OPF_BUILD"] = str(bdir)
            env["OPF_TARGET_CPU"] = target_cpu
            subprocess.run([sys.executable, str(SRC_V9 / "native_opf/build.py")], check=True, env=env)
            part_json = TMP_ABL / f"rows_{tier}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_ablation-worker",
                    tier,
                    target_cpu,
                    str(bdir),
                    str(part_json),
                    str(repeats),
                ],
                check=True,
            )
            all_rows.extend(json.loads(part_json.read_text(encoding="utf-8")))
    finally:
        if TMP_ABL.exists():
            shutil.rmtree(TMP_ABL, ignore_errors=True)
            if TMP_ABL.exists():
                print(f"WARNING: could not fully delete {TMP_ABL}", flush=True)
            else:
                print(f"Cleaned up {TMP_ABL} cleanly.", flush=True)

    with out_csv.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=ABLATION_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} ablation rows -> {out_csv}", flush=True)


# ============================================================================
# Task 5: Aggregate Machine-Readable Summary JSON
# ============================================================================
def _stats(vals):
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return dict(
        n=int(arr.size),
        median_ms=round(float(q50), 3),
        iqr_ms=round(float(q75 - q25), 3),
        q25_ms=round(float(q25), 3),
        q75_ms=round(float(q75), 3),
        min_ms=round(float(np.min(arr)), 3),
        max_ms=round(float(np.max(arr)), 3),
        mean_ms=round(float(np.mean(arr)), 3),
    )


def build_summary_json():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        hardware=dict(
            cpu="AMD Ryzen 7 9800X3D (8 physical cores / 16 logical threads)",
            gpu="NVIDIA GeForce RTX 3070 8GB",
            affinity_1t_mask=hex(MASK_1T),
            affinity_8t_mask=hex(MASK_8T),
        ),
        flagship_5rep={},
        rte_n1_v91={},
        unseen14_v91={},
        ablations_v91={},
    )

    # 1. Flagship 5-repeat
    f_csv = OUT_DIR / "flagship_5rep.csv"
    if f_csv.exists():
        rows = list(csv.DictReader(f_csv.open(encoding="utf-8")))
        by_case_arm = {}
        for r in rows:
            by_case_arm.setdefault(r["case"], {}).setdefault(r["arm"], []).append(r)

        per_case = {}
        for case in FLAGSHIP_6:
            if case not in by_case_arm:
                continue
            c_entry = {}
            for arm, grp in by_case_arm[case].items():
                ok_cnt = sum(int(x["ok"]) for x in grp)
                sol_cnt = sum(int(x["solver_ok"]) for x in grp)
                walls = [float(x["wall_ms"]) for x in grp]
                jl_tots = [float(x["jl_tot_ms"]) for x in grp]
                sym_sols = [float(x["sym_plus_solve_ms"]) for x in grp]
                costs = [float(x["cost"]) for x in grp if x["cost"] != ""]
                kkts = [float(x["kkt"]) for x in grp if x["kkt"] != ""]
                iters = [int(x["iters"]) for x in grp]
                statuses = sorted(set(x["status"] for x in grp))
                c_entry[arm] = dict(
                    config=grp[0]["config"],
                    affinity_mask=grp[0]["affinity_mask"],
                    ok=f"{ok_cnt}/{len(grp)}",
                    ok_count=ok_cnt,
                    n_repeats=len(grp),
                    solver_ok=f"{sol_cnt}/{len(grp)}",
                    wall=_stats(walls),
                    jl_tot=_stats(jl_tots),
                    sym_plus_solve=_stats(sym_sols),
                    iters_median=float(np.median(iters)),
                    statuses=statuses,
                    cost_median=round(float(np.median(costs)), 4) if costs else None,
                    max_kkt=float(max(kkts)) if kkts else None,
                )
            # Speedups of v91_8t and v91_1t against verified baselines (using median wall_ms)
            spdups = {}
            v8_med = c_entry.get("v91_8t", {}).get("wall", {}).get("median_ms")
            v1_med = c_entry.get("v91_1t", {}).get("wall", {}).get("median_ms")
            for ref in ("ipopt_ma27", "madnlp_ma27_qf", "madnlp_cudss_t8", "madnlp_cudss_t8_vabox"):
                if ref in c_entry and c_entry[ref]["ok_count"] == c_entry[ref]["n_repeats"]:
                    rmed = c_entry[ref]["wall"]["median_ms"]
                    rmean = c_entry[ref]["wall"]["mean_ms"]
                    v8_mean = c_entry["v91_8t"]["wall"]["mean_ms"]
                    v1_mean = c_entry["v91_1t"]["wall"]["mean_ms"]
                    spdups[ref] = dict(
                        v91_8t_median_x=round(rmed / v8_med, 2) if v8_med else None,
                        v91_8t_mean_x=round(rmean / v8_mean, 2) if v8_mean else None,
                        v91_1t_median_x=round(rmed / v1_med, 2) if v1_med else None,
                        v91_1t_mean_x=round(rmean / v1_mean, 2) if v1_mean else None,
                    )
            per_case[case] = dict(arms=c_entry, speedups=spdups)

        # Geometric-mean speedups across flagship cases (using optimal-basin cuDSS on 30000_goc!)
        gm_summary = {}
        for ref_label, ref_selector in (
            ("ipopt_ma27_5solved", lambda c: "ipopt_ma27" if c != "pglib_opf_case30000_goc" else None),
            ("madnlp_ma27_qf_all6", lambda c: "madnlp_ma27_qf"),
            ("madnlp_cudss_best_opt_basin_all6", lambda c: "madnlp_cudss_t8_vabox" if c == "pglib_opf_case30000_goc" else "madnlp_cudss_t8"),
        ):
            r8_med, r1_med = [], []
            for c in FLAGSHIP_6:
                if c not in per_case:
                    continue
                rk = ref_selector(c)
                if rk and rk in per_case[c]["speedups"]:
                    r8_med.append(per_case[c]["speedups"][rk]["v91_8t_median_x"])
                    r1_med.append(per_case[c]["speedups"][rk]["v91_1t_median_x"])
            if r8_med:
                gm_summary[ref_label] = dict(
                    n_cases=len(r8_med),
                    v91_8t_geomean_x=round(float(np.exp(np.mean(np.log(r8_med)))), 2),
                    v91_8t_min_x=round(float(min(r8_med)), 2),
                    v91_8t_max_x=round(float(max(r8_med)), 2),
                    v91_1t_geomean_x=round(float(np.exp(np.mean(np.log(r1_med)))), 2),
                    v91_1t_min_x=round(float(min(r1_med)), 2),
                    v91_1t_max_x=round(float(max(r1_med)), 2),
                )
        summary["flagship_5rep"] = dict(per_case=per_case, geomean_speedups=gm_summary)

    # 2. RTE N-1 v9.1
    n1_csv = OUT_DIR / "rte_n1_v91.csv"
    if n1_csv.exists():
        rows = list(csv.DictReader(n1_csv.open(encoding="utf-8")))
        by_case = {}
        for r in rows:
            by_case.setdefault(r["case"], []).append(r)
        for case, grp in by_case.items():
            conv = sum(int(x["ok"]) for x in grp)
            ext_v = sum(int(x["ext_ok"]) for x in grp)
            ok_ms = [float(x["solve_ms"]) for x in grp if int(x["ok"])]
            sum_ms = sum(float(x["solve_ms"]) for x in grp)
            warm_hits = sum(1 for x in grp if int(x["ok"]) and x["path"].startswith("warm") and "+" not in x["path"])
            base_ms = float(grp[0]["base_ms"])
            rank_ms = float(grp[0]["rank_ms"])
            par_wall_ms = float(grp[0]["par_wall_ms"])
            total_wall_ms = float(grp[0]["total_wall_ms"])
            kkts = [float(x["kkt"]) for x in grp if int(x["ok"]) and x["kkt"] != ""]
            dcs = [float(x["dcost_vs_base_pct"]) for x in grp if int(x["ok"]) and x["dcost_vs_base_pct"] != ""]
            summary["rte_n1_v91"][case] = dict(
                k=len(grp),
                nb=int(grp[0]["nb"]),
                ne=int(grp[0]["ne"]),
                converged=conv,
                dual_ext_verified=ext_v,
                warm_only_hits=warm_hits,
                base_ms=base_ms,
                rank_ms=rank_ms,
                par_wall_ms=par_wall_ms,
                total_wall_ms=total_wall_ms,
                cpu_sum_ms=round(sum_ms, 2),
                parallel_scaling_x=round(sum_ms / par_wall_ms, 2),
                throughput_screen_cont_s=round(len(grp) / (par_wall_ms / 1000.0), 2),
                throughput_e2e_cont_s=round(len(grp) / (total_wall_ms / 1000.0), 2),
                per_cont_median_ms=round(float(np.median(ok_ms)), 2) if ok_ms else None,
                per_cont_p95_ms=round(float(np.percentile(ok_ms, 95)), 2) if ok_ms else None,
                per_cont_max_ms=round(float(max(ok_ms)), 2) if ok_ms else None,
                max_kkt=max(kkts) if kkts else None,
                max_redispatch_delta_pct=max(dcs) if dcs else None,
            )

    # 3. AUDIT_14 Out-of-Panel v9.1
    u_csv = OUT_DIR / "unseen14_v91.csv"
    if u_csv.exists():
        rows = list(csv.DictReader(u_csv.open(encoding="utf-8")))
        for arm in ("v91_1t", "v91_8t"):
            a_rows = [r for r in rows if r["arm"] == arm]
            entry = {}
            for mode in ("seed", "cold", "warm"):
                mr = [r for r in a_rows if r["mode"] == mode]
                ok_cnt = sum(int(x["ok"]) for x in mr)
                ext_cnt = sum(int(x["ext_ok"]) for x in mr)
                walls = [float(x["wall_ms"]) for x in mr if int(x["ok"])]
                kkts = [float(x["kkt"]) for x in mr if int(x["ok"]) and x["kkt"] != ""]
                entry[mode] = dict(
                    ok=f"{ok_cnt}/{len(mr)}",
                    ok_count=ok_cnt,
                    total=len(mr),
                    ext_ok_count=ext_cnt,
                    wall=_stats(walls),
                    geomean_ms=round(float(np.exp(np.mean(np.log(walls)))), 3) if walls else None,
                    max_kkt=max(kkts) if kkts else None,
                )
            # Warm vs cold speedup paired on (case, scale, repeat)
            by_key = {}
            for r in a_rows:
                if r["mode"] in ("cold", "warm"):
                    by_key.setdefault((r["case"], r["scale"], r["repeat"]), {})[r["mode"]] = r
            w_ratios = [
                float(p["cold"]["wall_ms"]) / float(p["warm"]["wall_ms"])
                for p in by_key.values()
                if "cold" in p and "warm" in p and int(p["cold"]["ok"]) and int(p["warm"]["ok"])
            ]
            entry["warm_vs_cold_median_x"] = round(float(np.median(w_ratios)), 2) if w_ratios else None
            entry["warm_vs_cold_geomean_x"] = round(float(np.exp(np.mean(np.log(w_ratios)))), 2) if w_ratios else None
            summary["unseen14_v91"][arm] = entry

    # 4. Controlled ISA Ablations
    a_csv = OUT_DIR / "ablations_v91.csv"
    if a_csv.exists():
        rows = list(csv.DictReader(a_csv.open(encoding="utf-8")))
        by_case_th_tier = {}
        for r in rows:
            by_case_th_tier.setdefault(r["case"], {}).setdefault(f"{r['threads']}T", {}).setdefault(r["tier"], []).append(r)
        per_case_abl = {}
        for case in ABLATION_4:
            if case not in by_case_th_tier:
                continue
            per_case_abl[case] = {}
            for th in ("1T", "8T"):
                t_map = by_case_th_tier[case].get(th, {})
                th_entry = {}
                for tier in ("scalar", "avx2", "avx512"):
                    grp = t_map.get(tier, [])
                    if not grp:
                        continue
                    th_entry[tier] = dict(
                        target_cpu=grp[0]["target_cpu"],
                        ok=f"{sum(int(x['ok']) for x in grp)}/{len(grp)}",
                        wall=_stats([float(x["wall_ms"]) for x in grp]),
                        native=_stats([float(x["native_ms"]) for x in grp]),
                    )
                if "scalar" in th_entry and "avx2" in th_entry and "avx512" in th_entry:
                    s_med = th_entry["scalar"]["wall"]["median_ms"]
                    a2_med = th_entry["avx2"]["wall"]["median_ms"]
                    a5_med = th_entry["avx512"]["wall"]["median_ms"]
                    s_nat = th_entry["scalar"]["native"]["median_ms"]
                    a2_nat = th_entry["avx2"]["native"]["median_ms"]
                    a5_nat = th_entry["avx512"]["native"]["median_ms"]
                    th_entry["speedups_wall"] = dict(
                        avx2_vs_scalar_x=round(s_med / a2_med, 3),
                        avx512_vs_avx2_x=round(a2_med / a5_med, 3),
                        avx512_vs_scalar_x=round(s_med / a5_med, 3),
                    )
                    th_entry["speedups_native"] = dict(
                        avx2_vs_scalar_x=round(s_nat / a2_nat, 3),
                        avx512_vs_avx2_x=round(a2_nat / a5_nat, 3),
                        avx512_vs_scalar_x=round(s_nat / a5_nat, 3),
                    )
                per_case_abl[case][th] = th_entry
        summary["ablations_v91"] = per_case_abl

    out_json = OUT_DIR / "final_5rep_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote machine-readable summary -> {out_json}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Final 5-repeat pinned benchmark suite for native-opf v9.1")
    parser.add_argument("--only", choices=["flagship", "n1", "unseen14", "ablations", "summary"], default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--_ablation-worker", nargs=5, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._ablation_worker is not None:
        tier, target_cpu, bdir, out_json, reps = args._ablation_worker
        _ablation_worker_main(tier, target_cpu, Path(bdir), Path(out_json), int(reps))
        return

    if args.only == "n1":
        run_n1_v91()
    elif args.only == "unseen14":
        run_unseen14_v91()
    elif args.only == "ablations":
        run_ablations_v91(repeats=args.repeats)
    elif args.only == "flagship":
        run_flagship_5rep(repeats=args.repeats, cases=args.cases)
    elif args.only == "summary":
        build_summary_json()
    elif args.all:
        run_n1_v91()
        run_unseen14_v91()
        run_ablations_v91(repeats=args.repeats)
        run_flagship_5rep(repeats=args.repeats, cases=args.cases)
        build_summary_json()
    else:
        parser.error("Specify --only <task> or --all")


if __name__ == "__main__":
    main()
