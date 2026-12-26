"""Diagnose the 2 non-converged holdout grids (case1197.m and case145.m) with IPOPT + HSL MA27."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["OPF_LAB_ROOT"])
V9 = ROOT / "v9_moonshot"
HOLDOUT = V9 / "holdout_non_pglib"
sys.path.insert(0, str(V9))
sys.path.insert(0, str(HOLDOUT))

from bench_dev import load_solver_pkg
import run_holdout_benchmark as rhb


def main() -> None:
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", OPF_THREADS="1")
    v91_solver, v91_mat = load_solver_pkg("v91_diag", V9 / "src_v9", V9 / "src_v9/build")
    v91_audit = sys.modules["v91_diag.audit"]
    v91_start = sys.modules["v91_diag.start"]
    ext_a, ext_b = rhb.load_dual_verifiers_matpower_novabox()
    lib_ip, ipopt_dll, _cookies = rhb.load_ipopt_with_hsl()

    for label, path in [
        ("case1197.m", HOLDOUT / "cases/case1197.m"),
        ("case145.m", HOLDOUT / "cases_canonical_input/case145_input.m"),
    ]:
        raw = path.read_bytes()
        g, bnd, dem, _ = v91_mat.convert(raw)
        ext_a.PINS[path.name] = {"size": len(raw), "sha": rhb.git_blob_sha1(raw)}
        grid_a = ext_a.load(path)
        peer_b = ext_b.parse_pglib_m(path)
        print(f"=== {label} (nb={g.nb}, ng={g.ng}, ne={g.ne}, rated={int(g.has_rate_mask.sum())}) ===")
        print(
            f"  Pd_sum={dem[:g.nb].sum():.3f} pu, Qd_sum={dem[g.nb:].sum():.3f} pu | "
            f"Pg_sum=[{g.pg_min.sum():.3f}, {g.pg_max.sum():.3f}], Qg_sum=[{g.qg_min.sum():.3f}, {g.qg_max.sum():.3f}]"
        )
        print(
            f"  Vm=[{g.vm_min.min():.4f}, {g.vm_max.max():.4f}], R/X median={np.median(np.abs(g.r_pu / np.where(g.x_pu != 0, g.x_pu, 1e-12))):.3f}, "
            f"min_x={g.x_pu.min():.4e}, max_r={g.r_pu.max():.4e}, neg_r={(g.r_pu < 0).sum()}, neg_x={(g.x_pu < 0).sum()}"
        )
        for mu in ("monotone", "adaptive"):
            pt, au, info = rhb.solve_ipopt_ma27_novabox(
                lib_ip,
                ipopt_dll,
                g,
                bnd,
                dem,
                v91_start._transformer_start,
                v91_audit.verify,
                v91_start.Point,
                mu_strategy=mu,
                scaling="mc19",
                compl_inf_tol=1e-11 if mu == "monotone" else 1e-10,
                max_wall=60.0,
                max_iter=350,
            )
            ext_rep = rhb.verify_dual(ext_a, ext_b, grid_a, peer_b, g, dem, pt, au)
            print(
                f"  IPOPT({mu:8s}): status={info['status']} (2=infeas) iters={info['iters']} "
                f"wall={info['wall_ms']:.1f}ms au_ok={au.get('ok')} ext_ok={ext_rep['ext_ok']} "
                f"cost={au.get('cost', float('nan')):.4f} kkt={au.get('kkt', float('nan')):.2e} "
                f"pf={au.get('pf', float('nan')):.2e} ineq={au.get('ineq', float('nan')):.2e}"
            )


if __name__ == "__main__":
    main()
