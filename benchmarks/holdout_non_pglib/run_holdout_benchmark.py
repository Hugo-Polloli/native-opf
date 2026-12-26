"""Non-PGLib genuine holdout benchmark & dual external float64 KKT verifier for native-opf v9.1.

Strictly read-only with respect to src_v9/ and build/round4/. Writes ONLY inside
v9_moonshot/holdout_non_pglib/. Single-shot solves only (light CPU footprint).
"""

from __future__ import annotations

import csv
import ctypes as ct
import hashlib
import json
import math
import os
import re
import shutil
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
HOLDOUT = V9 / "holdout_non_pglib"
CASES_RAW = HOLDOUT / "cases"
CASES_CANON = HOLDOUT / "cases_canonical_input"
PGLIB_DIR = ROOT / "build/round9/rc/cases"
R4 = ROOT / "build/round4"
HSL_BIN = V9 / "tmp_hsl/CoinHSL-archive.v2023.11.17.x86_64-w64-mingw32-libgfortran5/bin"
HSL_DLL = HSL_BIN / "libhsl.dll"

MATPOWER_COMMIT = "a3a6d8241ef594244c93c14ea49e825c171c2e1b"
PM_COMMIT = "a4dc99638e39855bf5bad8b220a6ad665862f366"

sys.path.insert(0, str(V9))
import bench_unseen_14 as bu
from bench_dev import load_solver_pkg


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def load_dual_verifiers_matpower_novabox():
    """Load both independent float64 KKT verifiers in memory with true MATPOWER semantics:
    - unbounded non-slack va (va_box_pi=False)
    - MATPOWER unrated branches (rateA == 0 -> no thermal constraint)
    - MATPOWER unconstrained angle diff (angmin == angmax == 0 -> [-2*pi, 2*pi])
    - MATPOWER polynomial degree 1..3 (ncost in {1, 2, 3})
    """
    def replace_once(text: str, old: str, new: str) -> str:
        cnt = text.count(old)
        if cnt != 1:
            raise RuntimeError(f"patch mismatch (count={cnt}): {old!r}")
        return text.replace(old, new)

    def load_mod(name: str, path: Path, text: str):
        m = types.ModuleType(name)
        m.__file__ = str(path)
        sys.modules[name] = m
        exec(compile(text, str(path), "exec"), vars(m))
        return m

    f1 = R4 / "audit_astra/source_audit.py"
    src_a = f1.read_text(encoding="utf-8")

    # 1) Allow optional parens/semicolon on function header & UTF-8 BOM & non-matching stem
    src_a = replace_once(
        src_a,
        '    require(next(it) == "function mpc = " + path.stem, "function identity")',
        '    hdr = next(it).lstrip("\\ufeff")\n'
        '    require(re.match(r"function\\s+mpc\\s*=\\s*\\w+", hdr) is not None, "function identity")',
    )
    # 2) Allow scientific notation / whitespace in baseMVA
    src_a = replace_once(
        src_a,
        '    base = float(re.fullmatch(r"mpc\\.baseMVA = ([\\d.]+);", next(it))[1])',
        '    base = float(re.fullmatch(r"mpc\\.baseMVA\\s*=\\s*([\\d.eE+-]+)\\s*;", next(it))[1])',
    )
    # 3) Allow optional mpc.areas table & flexible table header/row separators (commas, no trailing semicolon on last row)
    src_a = replace_once(
        src_a,
        '    for header in it:\n'
        '        key = re.fullmatch(r"mpc\\.(bus|gen|branch|gencost) = \\[", header)[1]\n'
        '        require(key not in tables, "duplicate table")\n'
        '        rows = []\n'
        '        while (line := next(it)) != "];":\n'
        '            require(line.endswith(";"), "row delimiter")\n'
        '            rows.append([float(word) for word in line[:-1].split()])\n'
        '        tables[key] = np.asarray(rows, dtype=np.float64)\n'
        '        require(np.isfinite(tables[key]).all(), "nonfinite source")',
        '    raw_txt = "\\n".join(lines)\n'
        '    for m_tbl in re.finditer(r"mpc\\.(bus|gen|branch|gencost|areas)\\s*=\\s*\\[(.*?)\\]\\s*;", raw_txt, flags=re.S):\n'
        '        key, body = m_tbl.group(1), m_tbl.group(2)\n'
        '        require(key not in tables, "duplicate table")\n'
        '        rows = []\n'
        '        for r_line in re.split(r"[;\\n]+", body):\n'
        '            s_line = r_line.strip()\n'
        '            if s_line:\n'
        '                rows.append([float(w) for w in re.split(r"[\\s,]+", s_line) if w])\n'
        '        tables[key] = np.asarray(rows, dtype=np.float64)\n'
        '        require(np.isfinite(tables[key]).all(), "nonfinite source")',
    )
    # 4) Isolated buses + capability curves + general poly degree 1..3
    src_a = replace_once(
        src_a,
        '    require(\n'
        '        b.shape[1] == e.shape[1] == 13 and g.shape[1] in (10, 21) and not g[:, 10:20].any(),\n'
        '        "unexpected schema or capability curves",\n'
        '    )\n'
        '    require(\n'
        '        c.shape == (len(g), 7) and (c[:, 0] == 2).all() and (c[:, 3] == 3).all(),\n'
        '        "need one quadratic or lower polynomial per generator",\n'
        '    )\n'
        '    require(\n'
        '        np.isin(b[:, 1], [1, 2, 3]).all()',
        '    require(\n'
        '        b.shape[1] == e.shape[1] == 13 and g.shape[1] in (10, 21) and (g.shape[1] == 10 or not g[:, 10:16].any()),\n'
        '        "unexpected schema or capability curves",\n'
        '    )\n'
        '    require(\n'
        '        len(c) == len(g) and 5 <= c.shape[1] <= 7 and (c[:, 0] == 2).all(),\n'
        '        "need one quadratic or lower polynomial per generator",\n'
        '    )\n'
        '    c_norm = np.zeros((len(g), 7), dtype=np.float64)\n'
        '    c_norm[:, :4] = c[:, :4]\n'
        '    for _j, _row in enumerate(c):\n'
        '        _q = int(_row[3])\n'
        '        require(1 <= _q <= 3 and _q == _row[3] and 4 + _q <= len(_row) and not _row[4 + _q :].any(), "cost degree")\n'
        '        c_norm[_j, 7 - _q : 7] = _row[4 : 4 + _q]\n'
        '    c = c_norm\n'
        '    inactive = b[:, 1] == 4\n'
        '    require(not np.any(b[inactive, 2:4]), "isolated injection")\n'
        '    require(not np.isin(e[e[:, 10] == 1, :2], b[inactive, 0]).any() and not np.isin(g[g[:, 7] == 1, 0], b[inactive, 0]).any(), "isolated device")\n'
        '    b = b[~inactive]\n'
        '    require(\n'
        '        np.isin(b[:, 1], [1, 2, 3]).all()',
    )
    # 5) MATPOWER unrated branches (rateA >= 0) & unconstrained angle bounds (0, 0 -> [-360, 360])
    src_a = replace_once(
        src_a,
        '    require(\n'
        '        (f != t).all()\n'
        '        and (e[:, 5] > 0).all()\n'
        '        and (e[:, 8] >= 0).all()\n'
        '        and (e[:, 11] < e[:, 12]).all()\n'
        '        and (abs(e[:, 11:13]) < 360).all(),\n'
        '        "unsupported branch",\n'
        '    )',
        '    ang_deg = e[:, 11:13].copy()\n'
        '    zero_ang = (ang_deg[:, 0] == 0.0) & (ang_deg[:, 1] == 0.0)\n'
        '    ang_deg[zero_ang, 0] = -360.0\n'
        '    ang_deg[zero_ang, 1] = 360.0\n'
        '    require(\n'
        '        (f != t).all()\n'
        '        and (e[:, 5] >= 0).all()\n'
        '        and (e[:, 8] >= 0).all()\n'
        '        and (ang_deg[:, 0] < ang_deg[:, 1]).all()\n'
        '        and (abs(ang_deg) <= 360).all(),\n'
        '        "unsupported branch",\n'
        '    )',
    )
    src_a = replace_once(
        src_a,
        '        rate=e[:, 5] / base,\n'
        '        bounds=np.deg2rad(e[:, 11:13]),',
        '        rate=e[:, 5] / base,\n'
        '        rated=e[:, 5] > 0,\n'
        '        bounds=np.deg2rad(ang_deg),',
    )
    # 6) True unbounded non-slack va (va_box_pi=False)
    src_a = replace_once(src_a, "    va = np.full(n, np.pi)", "    va = np.full(n, np.inf)")
    src_a = replace_once(
        src_a,
        "    lp, lq, mf, mt = np.split(lam, [a.n, 2 * a.n, 2 * a.n + a.k])",
        "    nr = int(a.rated.sum())\n"
        "    lp, lq, mf_r, mt_r = np.split(lam, [a.n, 2 * a.n, 2 * a.n + nr])\n"
        "    mf = np.zeros(a.k, dtype=np.float64)\n"
        "    mt = np.zeros(a.k, dtype=np.float64)\n"
        "    mf[a.rated] = mf_r\n"
        "    mt[a.rated] = mt_r",
    )
    src_a = replace_once(
        src_a,
        '            lam = vec("lam_g", lam_g, 2 * (a.n + a.k))',
        '            nr = int(a.rated.sum())\n'
        '            lam = vec("lam_g", lam_g, 2 * (a.n + nr))',
    )
    src_a = replace_once(
        src_a,
        "            mu, rate = lam[2 * a.n :], np.tile(a.rate, 2)\n"
        "            pf = max(_max(abs(bal.real)), _max(abs(bal.imag)), abs(float(x[slack])))\n"
        "            box = np.maximum(0.0, np.maximum(-low, -high))\n"
        "            stat = _max(abs((grad + z)[free]))\n"
        "            fixed = _max(abs(low[~free]))\n"
        "            fb_box = _pair(low[free], high[free], z[free])\n"
        "            fb_line = _fb(rate**2 - abs(flow) ** 2, mu)\n"
        "            fb_angle = _pair(l, h, angle)\n"
        "            angle_err = max(_max(-l), _max(-h))\n"
        "            negative = _max(-mu)\n"
        "            kkt = max(pf, stat, fixed, fb_box, fb_line, fb_angle, negative)\n"
        "            thermal = abs(flow) - rate\n"
        "            ineq = max(\n"
        "                _max(np.delete(box, slack)),\n"
        "                _max(thermal),\n"
        "                angle_err,\n"
        "                _max(abs(x[a.n : 2 * a.n]) - np.pi),\n"
        "            )",
        "            mu = lam[2 * a.n :]\n"
        "            rmask = np.tile(a.rated, 2)\n"
        "            rate_r = np.tile(a.rate[a.rated], 2)\n"
        "            flow_r = flow[rmask]\n"
        "            pf = max(_max(abs(bal.real)), _max(abs(bal.imag)), abs(float(x[slack])))\n"
        "            box = np.maximum(0.0, np.maximum(-low, -high))\n"
        "            stat = _max(abs((grad + z)[free]))\n"
        "            fixed = _max(abs(low[~free]))\n"
        "            f_lo = free & np.isfinite(a.lo)\n"
        "            f_hi = free & np.isfinite(a.hi)\n"
        "            fb_box = max(\n"
        "                _fb(low[f_lo], np.maximum(-z[f_lo], 0.0)),\n"
        "                _fb(high[f_hi], np.maximum(z[f_hi], 0.0)),\n"
        "                _max(-z[free & ~np.isfinite(a.lo)]),\n"
        "                _max(z[free & ~np.isfinite(a.hi)]),\n"
        "            )\n"
        "            fb_line = _fb(rate_r**2 - abs(flow_r) ** 2, mu)\n"
        "            fb_angle = _pair(l, h, angle)\n"
        "            angle_err = max(_max(-l), _max(-h))\n"
        "            negative = _max(-mu)\n"
        "            kkt = max(pf, stat, fixed, fb_box, fb_line, fb_angle, negative)\n"
        "            thermal = abs(flow_r) - rate_r\n"
        "            ineq = max(\n"
        "                _max(np.delete(box, slack)),\n"
        "                _max(thermal),\n"
        "                angle_err,\n"
        "            )",
    )
    src_a = replace_once(
        src_a,
        '                "thermal_from": _max(thermal[: a.k]),\n'
        '                "thermal_to": _max(thermal[a.k :]),',
        '                "thermal_from": _max(thermal[: nr]),\n'
        '                "thermal_to": _max(thermal[nr :]),',
    )

    ext_a = load_mod("ext_source_audit_holdout", f1, src_a)
    ext_a.PINS = {}

    f2 = R4 / "audit_neon/verifier.py"
    src_b = replace_once(
        f2.read_text(encoding="utf-8"),
        '"branch", "gencost"}',
        '"branch", "gencost", "areas"}',
    )
    ext_b = load_mod("ext_verifier_holdout", f2, src_b)
    return ext_a, ext_b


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


def solve_ipopt_ma27_novabox(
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
    scaling="mc19",
    compl_inf_tol=1e-11,
    max_wall=180.0,
    max_iter=350,
):
    """Single-shot IPOPT 3.14.20 + HSL MA27 with true unbounded va (novabox)."""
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
        np.column_stack(
            (
                grid.Gff,
                grid.Bff,
                grid.Gft,
                grid.Bft,
                grid.Gtt,
                grid.Btt,
                grid.Gtf,
                grid.Btf,
                np.where(rated, grid.rate_a_sq, np.inf),
                bounds,
            )
        ),
        dtype=np.float64,
    )
    pg_min = np.asarray(grid.pg_min, dtype=np.float64)
    pg_max = np.where(np.asarray(grid.free_pg_mask, dtype=bool), grid.pg_max, pg_min)
    qg_min = np.asarray(grid.qg_min, dtype=np.float64)
    qg_max = np.where(np.asarray(grid.free_qg_mask, dtype=bool), grid.qg_max, qg_min)
    cs = float(grid.cost_scale)
    gens = np.ascontiguousarray(
        np.column_stack(
            (
                grid.gen_bus_idx,
                pg_min,
                pg_max,
                qg_min,
                qg_max,
                grid.c2 / cs,
                grid.c1 / cs,
                grid.c0 / cs,
            )
        ),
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
            lib.set_str_option(ptr, b"mu_oracle", b"quality-function")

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
        status = int(
            lib.solve_ipopt(ptr, pd, qd, x, lam_g, z_l, z_u, ct.byref(iters), ct.byref(cb_ms), ct.byref(evals))
        )
        native_ms = (perf_counter() - t_nat) * 1000.0
    finally:
        lib.destroy_ipopt(ptr)

    pt = None
    audit = dict(ok=False, error="nonfinite")
    if (
        np.isfinite(x).all()
        and np.isfinite(lam_g).all()
        and np.isfinite(z_l).all()
        and np.isfinite(z_u).all()
    ):
        pt = point_cls(x, lam_g[:-ne].copy(), z_u - z_l)
        pt.angle = lam_g[-ne:].copy()
        audit = audit_fn(grid, pt, demand, bounds, pt.angle)
    wall_ms = (perf_counter() - t0) * 1000.0
    return pt, audit, dict(
        wall_ms=wall_ms,
        native_ms=native_ms,
        iters=int(iters.value),
        status=str(status),
        solver_ok=int(status in (0, 1)),
        mu_strategy=mu_strategy,
    )


def verify_dual(ext_a, ext_b, grid_a, peer_b, g, dem, pt, au):
    if pt is None:
        return dict(ext_ok=0, ext_a_ok=0, ext_b_ok=0, ext_a_kkt="", ext_b_kkt="", ext_a_err="no_point", ext_b_err="no_point")
    cost_val = au.get("cost") if np.isfinite(au.get("cost", float("nan"))) else None
    ra = ext_a.verify(grid_a, 1.0, pt.x, pt.lam_g, pt.lam_x, pt.angle, float(g.cost_scale), demand=dem, cost=cost_val)
    mapping = ext_b.MappingSpec(va_box_pi=False, cost_scale=float(g.cost_scale))
    rb = ext_b.verify_dispatch(
        peer_b,
        x=pt.x,
        lam_g=pt.lam_g,
        lam_x=pt.lam_x,
        angle=pt.angle,
        load_scale=1.0,
        demand=dem,
        mapping=mapping,
        reported_cost=cost_val,
    )
    a_ok = int(bool(ra.get("ok", False)))
    b_ok = int(bool(rb.get("ok", False)))
    return dict(
        ext_ok=int(a_ok and b_ok),
        ext_a_ok=a_ok,
        ext_b_ok=b_ok,
        ext_a_kkt=f"{ra['kkt']:.3e}" if "kkt" in ra and np.isfinite(ra["kkt"]) else "",
        ext_b_kkt=f"{rb['kkt']:.3e}" if "kkt" in rb and np.isfinite(rb["kkt"]) else "",
        ext_a_err=ra.get("error", ""),
        ext_b_err=rb.get("error", ""),
    )


def main() -> None:
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    os.environ["OPF_THREADS"] = "1"
    v91_solver, v91_mat = load_solver_pkg("v91_holdout", V9 / "src_v9", V9 / "src_v9/build")
    v91_audit = sys.modules["v91_holdout.audit"]
    v91_start = sys.modules["v91_holdout.start"]

    ext_a, ext_b = load_dual_verifiers_matpower_novabox()

    # Build PGLib v23.07 index (SHA-256 + (nb, ng, ne) + electrical comparison)
    corpus = json.loads((V9 / "src_v9/corpus.json").read_bytes())
    pglib_sha256: dict[str, str] = {}
    pglib_by_shape: dict[tuple[int, int, int], list[tuple[str, object, object, object]]] = {}
    for entry in corpus["files"]:
        p = PGLIB_DIR / entry["path"]
        raw = p.read_bytes()
        pglib_sha256[hashlib.sha256(raw).hexdigest()] = entry["path"]
        g, bnd, d, _ = v91_mat.convert(raw)
        pglib_by_shape.setdefault((int(g.nb), int(g.ng), int(g.ne)), []).append((entry["path"], g, bnd, d))

    # Warm up v9.1 DLL & Rayon pool on tiny case9.m (untimed)
    w_raw = (CASES_RAW / "case9.m").read_bytes()
    wg, wb, wd, _ = v91_mat.convert(w_raw)
    for th in ("1", "8"):
        os.environ["OPF_THREADS"] = th
        v91_solver.Solver(wg, wb).solve(wd)

    # Catalog every fetched upstream file
    all_raw = sorted(CASES_RAW.glob("*.m"), key=lambda p: p.name.lower())

    # IPOPT + HSL MA27 representative large holdout targets
    IPOPT_TARGETS = {
        "case_ACTIVSg2000.m",
        "case_ACTIVSg10k.m",
        "case_ACTIVSg25k.m",
        "case_ACTIVSg70k.m",
        "case6495rte.m",
        "case13659pegase.m",
    }
    lib_ip, ipopt_dll, _cookies = load_ipopt_with_hsl()

    # Warm up IPOPT+MA27 once on case9.m (untimed)
    solve_ipopt_ma27_novabox(
        lib_ip, ipopt_dll, wg, wb, wd, v91_start._transformer_start, v91_audit.verify, v91_start.Point, max_wall=30.0
    )

    fieldnames = [
        "case",
        "source_repo",
        "source_commit",
        "track",
        "raw_sha256",
        "pglib_sha_match",
        "distinctness",
        "raw_convert_ok",
        "raw_convert_error",
        "nb",
        "ng",
        "ne",
        "n_rated",
        "v91_1t_ok",
        "v91_1t_ext_ok",
        "v91_1t_ext_a_ok",
        "v91_1t_ext_b_ok",
        "v91_1t_wall_ms",
        "v91_1t_solve_ms",
        "v91_1t_iters",
        "v91_1t_path",
        "v91_1t_cost",
        "v91_1t_kkt",
        "v91_1t_ext_a_kkt",
        "v91_1t_ext_b_kkt",
        "v91_1t_va_max_abs",
        "v91_8t_ok",
        "v91_8t_ext_ok",
        "v91_8t_ext_a_ok",
        "v91_8t_ext_b_ok",
        "v91_8t_wall_ms",
        "v91_8t_solve_ms",
        "v91_8t_iters",
        "v91_8t_path",
        "v91_8t_cost",
        "v91_8t_kkt",
        "v91_8t_ext_a_kkt",
        "v91_8t_ext_b_kkt",
        "v91_8t_va_max_abs",
        "ipopt_tested",
        "ipopt_ok",
        "ipopt_ext_ok",
        "ipopt_wall_ms",
        "ipopt_native_ms",
        "ipopt_iters",
        "ipopt_status",
        "ipopt_mu_strategy",
        "ipopt_cost",
        "ipopt_kkt",
        "speedup_1t_vs_ipopt",
        "speedup_8t_vs_ipopt",
        "cost_diff_pct_vs_ipopt",
        "notes",
    ]

    rows = []
    out_csv = HOLDOUT / "holdout_results.csv"

    print(f"Processing {len(all_raw)} genuine non-PGLib upstream files...\n", flush=True)

    for raw_p in all_raw:
        name = raw_p.name
        is_pm = name.startswith("pm_")
        repo = "PowerModels.jl" if is_pm else "MATPOWER"
        commit = PM_COMMIT if is_pm else MATPOWER_COMMIT
        raw_bytes = raw_p.read_bytes()
        h256 = hashlib.sha256(raw_bytes).hexdigest()
        sha_match = pglib_sha256.get(h256, "")

        # 1) Try verbatim matcase.convert first
        raw_conv_ok = 0
        raw_conv_err = ""
        eval_path = None
        track = "rejected"
        notes = ""

        try:
            g, bounds, dem, _ = v91_mat.convert(raw_bytes)
            raw_conv_ok = 1
            eval_path = raw_p
            track = "verbatim"
        except Exception as exc:
            raw_conv_err = str(exc).replace("\r", " ").replace("\n", " ")[:180]
            # Check if canonical input-only projection exists & parses
            canon_p = CASES_CANON / (raw_p.stem + "_input.m")
            if canon_p.exists():
                try:
                    g, bounds, dem, _ = v91_mat.convert(canon_p.read_bytes())
                    eval_path = canon_p
                    track = "canonical_input_projection"
                    notes = "Stripped ONLY string labels (bus_name/genfuel/gentype) & post-solve cols (>13/21/13); zero electrical edits"
                except Exception as exc2:
                    notes = f"canonical projection also rejected: {exc2}"

        base_row = {k: "" for k in fieldnames}
        base_row.update(
            case=name,
            source_repo=repo,
            source_commit=commit[:12],
            track=track,
            raw_sha256=h256,
            pglib_sha_match=sha_match or "NONE",
            raw_convert_ok=raw_conv_ok,
            raw_convert_error=raw_conv_err,
            ipopt_tested=0,
            notes=notes,
        )

        if eval_path is None:
            base_row["distinctness"] = "REJECTED_BY_PARSER"
            rows.append(base_row)
            print(f"[REJ  ] {name:24s} | {raw_conv_err[:80]}", flush=True)
            continue

        # Distinctness against all 198 PGLib v23.07 files
        shape = (int(g.nb), int(g.ng), int(g.ne))
        matches = pglib_by_shape.get(shape, [])
        if not matches:
            distinct = "NEW_TOPOLOGY_ABSENT_FROM_PGLIB"
        else:
            diff_fields = set()
            all_diff = True
            for mp, mg, mbnd, md in matches:
                same_d = np.allclose(dem, md)
                same_c = np.allclose(g.c1, mg.c1) and np.allclose(g.c2, mg.c2)
                same_r = np.allclose(g.rate_a, mg.rate_a)
                same_b = np.allclose(bounds, mbnd)
                if same_d and same_c and same_r and same_b:
                    all_diff = False
                if not same_d:
                    diff_fields.add("demand")
                if not same_c:
                    diff_fields.add("cost")
                if not same_r:
                    diff_fields.add("rateA")
                if not same_b:
                    diff_fields.add("anglim")
            distinct = (
                f"DISTINCT_PARAMS_VS_PGLIB({','.join(sorted(diff_fields))})"
                if all_diff
                else "IDENTICAL_TO_PGLIB"
            )

        base_row.update(
            distinctness=distinct,
            nb=int(g.nb),
            ng=int(g.ng),
            ne=int(g.ne),
            n_rated=int(g.has_rate_mask.sum()),
        )

        # Register file in ext_a.PINS and parse with both independent verifiers
        eval_bytes = eval_path.read_bytes()
        ext_a.PINS[eval_path.name] = {"size": len(eval_bytes), "sha": git_blob_sha1(eval_bytes)}
        grid_a = ext_a.load(eval_path)
        peer_b = ext_b.parse_pglib_m(eval_path)

        # Solve v9.1 1T and 8T (single clean solve each)
        v91_res = {}
        for th_label, th_val in (("1t", "1"), ("8t", "8")):
            os.environ["OPF_THREADS"] = th_val
            t0 = perf_counter()
            pt, au, tr = v91_solver.Solver(g, bounds).solve(dem)
            wall_ms = (perf_counter() - t0) * 1000.0
            solve_ms = sum(h["solve_ms"] for h in tr)
            iters = sum(h["it"] for h in tr)
            path_str = "+".join(h["method"] + str(h["it"]) for h in tr)
            ext_rep = verify_dual(ext_a, ext_b, grid_a, peer_b, g, dem, pt, au)
            ok = int(pt is not None and bool(au.get("ok", False)) and bool(ext_rep["ext_ok"]))
            va_max = float(np.max(np.abs(pt.x[g.nb : 2 * g.nb]))) if pt is not None else float("nan")
            v91_res[th_label] = dict(
                ok=ok,
                wall_ms=wall_ms,
                solve_ms=solve_ms,
                cost=float(au["cost"]) if "cost" in au and np.isfinite(au["cost"]) else float("nan"),
                kkt=float(au["kkt"]) if "kkt" in au and np.isfinite(au["kkt"]) else float("nan"),
                path=path_str,
                ext_rep=ext_rep,
            )
            base_row.update(
                {
                    f"v91_{th_label}_ok": ok,
                    f"v91_{th_label}_ext_ok": ext_rep["ext_ok"],
                    f"v91_{th_label}_ext_a_ok": ext_rep["ext_a_ok"],
                    f"v91_{th_label}_ext_b_ok": ext_rep["ext_b_ok"],
                    f"v91_{th_label}_wall_ms": f"{wall_ms:.2f}",
                    f"v91_{th_label}_solve_ms": f"{solve_ms:.2f}",
                    f"v91_{th_label}_iters": iters,
                    f"v91_{th_label}_path": path_str,
                    f"v91_{th_label}_cost": f"{au['cost']:.4f}" if "cost" in au and np.isfinite(au["cost"]) else "",
                    f"v91_{th_label}_kkt": f"{au['kkt']:.3e}" if "kkt" in au and np.isfinite(au["kkt"]) else "",
                    f"v91_{th_label}_ext_a_kkt": ext_rep["ext_a_kkt"],
                    f"v91_{th_label}_ext_b_kkt": ext_rep["ext_b_kkt"],
                    f"v91_{th_label}_va_max_abs": f"{va_max:.6f}" if np.isfinite(va_max) else "",
                }
            )
            if not ok:
                err_extra = f"v91_{th_label} fail: au_err={au.get('error','')}, a_err={ext_rep['ext_a_err']}, b_err={ext_rep['ext_b_err']}"
                base_row["notes"] = (base_row["notes"] + "; " + err_extra).strip("; ")

        # Optional IPOPT + HSL MA27 head-to-head on representative large holdout grids
        ip_str = ""
        if name in IPOPT_TARGETS:
            base_row["ipopt_tested"] = 1
            mw = 240.0 if g.nb >= 60000 else 180.0
            pt_ip, au_ip, info_ip = solve_ipopt_ma27_novabox(
                lib_ip,
                ipopt_dll,
                g,
                bounds,
                dem,
                v91_start._transformer_start,
                v91_audit.verify,
                v91_start.Point,
                mu_strategy="monotone",
                scaling="mc19",
                compl_inf_tol=1e-11,
                max_wall=mw,
                max_iter=350,
            )
            ext_ip = verify_dual(ext_a, ext_b, grid_a, peer_b, g, dem, pt_ip, au_ip)
            ip_ok = int(pt_ip is not None and bool(au_ip.get("ok", False)) and bool(ext_ip["ext_ok"]))
            # If monotone did not converge cleanly, also try adaptive quality-function (honestly recorded)
            if not ip_ok:
                pt_ip2, au_ip2, info_ip2 = solve_ipopt_ma27_novabox(
                    lib_ip,
                    ipopt_dll,
                    g,
                    bounds,
                    dem,
                    v91_start._transformer_start,
                    v91_audit.verify,
                    v91_start.Point,
                    mu_strategy="adaptive",
                    scaling="mc19",
                    compl_inf_tol=1e-10,
                    max_wall=mw,
                    max_iter=350,
                )
                ext_ip2 = verify_dual(ext_a, ext_b, grid_a, peer_b, g, dem, pt_ip2, au_ip2)
                ip_ok2 = int(pt_ip2 is not None and bool(au_ip2.get("ok", False)) and bool(ext_ip2["ext_ok"]))
                if ip_ok2:
                    pt_ip, au_ip, info_ip, ext_ip, ip_ok = pt_ip2, au_ip2, info_ip2, ext_ip2, ip_ok2
                else:
                    base_row["notes"] = (base_row["notes"] + f"; ipopt mono st={info_ip['status']} & adapt st={info_ip2['status']}").strip("; ")

            base_row.update(
                ipopt_ok=ip_ok,
                ipopt_ext_ok=ext_ip["ext_ok"],
                ipopt_wall_ms=f"{info_ip['wall_ms']:.2f}",
                ipopt_native_ms=f"{info_ip['native_ms']:.2f}",
                ipopt_iters=info_ip["iters"],
                ipopt_status=info_ip["status"],
                ipopt_mu_strategy=info_ip["mu_strategy"],
                ipopt_cost=f"{au_ip['cost']:.4f}" if "cost" in au_ip and np.isfinite(au_ip["cost"]) else "",
                ipopt_kkt=f"{au_ip['kkt']:.3e}" if "kkt" in au_ip and np.isfinite(au_ip["kkt"]) else "",
            )
            if ip_ok and v91_res["1t"]["ok"]:
                sp1 = info_ip["wall_ms"] / v91_res["1t"]["wall_ms"]
                sp8 = info_ip["wall_ms"] / v91_res["8t"]["wall_ms"]
                c_ip = float(au_ip["cost"])
                c_v9 = v91_res["1t"]["cost"]
                denom = min(abs(c_ip), abs(c_v9))
                cdiff = 100.0 * (c_v9 - c_ip) / denom if denom > 0 else 0.0
                base_row.update(
                    speedup_1t_vs_ipopt=f"{sp1:.2f}x",
                    speedup_8t_vs_ipopt=f"{sp8:.2f}x",
                    cost_diff_pct_vs_ipopt=f"{cdiff:+.6f}%",
                )
                ip_str = f" | IPOPT={info_ip['wall_ms']:8.1f}ms (1T={sp1:.2f}x, 8T={sp8:.2f}x, dC={cdiff:+.4f}%)"
            else:
                ip_str = f" | IPOPT_FAIL(ok={ip_ok}, st={info_ip['status']}, wall={info_ip['wall_ms']:.1f}ms)"

        rows.append(base_row)
        tag = "VERB " if track == "verbatim" else "CANON"
        r1 = v91_res["1t"]
        r8 = v91_res["8t"]
        print(
            f"[{tag}] {name:24s} | nb={g.nb:5d} ng={g.ng:4d} ne={g.ne:5d} | "
            f"1T={r1['wall_ms']:7.1f}ms ok={r1['ok']} ext={r1['ext_rep']['ext_ok']} | "
            f"8T={r8['wall_ms']:7.1f}ms ok={r8['ok']} ext={r8['ext_rep']['ext_ok']} | "
            f"kkt={r1['kkt']:.1e} {r1['path']}{ip_str}",
            flush=True,
        )

    with out_csv.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    verb_rows = [r for r in rows if r["track"] == "verbatim"]
    canon_rows = [r for r in rows if r["track"] == "canonical_input_projection"]
    rej_rows = [r for r in rows if r["track"] == "rejected"]
    print("\n=== SUMMARY ===", flush=True)
    print(f"Total upstream non-PGLib files attempted: {len(rows)}", flush=True)
    print(
        f"  Track 1 (Verbatim matcase.convert): {len(verb_rows)} grids | "
        f"v9.1-1T dual-KKT PASS={sum(int(r['v91_1t_ok']) for r in verb_rows)}/{len(verb_rows)} | "
        f"v9.1-8T dual-KKT PASS={sum(int(r['v91_8t_ok']) for r in verb_rows)}/{len(verb_rows)}",
        flush=True,
    )
    print(
        f"  Track 2 (Canonical input-only projection): {len(canon_rows)} grids | "
        f"v9.1-1T dual-KKT PASS={sum(int(r['v91_1t_ok']) for r in canon_rows)}/{len(canon_rows)} | "
        f"v9.1-8T dual-KKT PASS={sum(int(r['v91_8t_ok']) for r in canon_rows)}/{len(canon_rows)}",
        flush=True,
    )
    print(f"  Track 3 (Rejected by matcase.convert): {len(rej_rows)} grids", flush=True)
    print(f"Saved: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
