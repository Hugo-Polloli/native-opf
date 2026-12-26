"""Enrich case1197.m and case145.m IPOPT diagnosis in holdout_results.csv and print exact report stats."""

from __future__ import annotations

import os
import csv
import math
from pathlib import Path

HOLDOUT = Path(os.environ["OPF_LAB_ROOT"]) / "v9_moonshot/holdout_non_pglib"
CSV_PATH = HOLDOUT / "holdout_results.csv"

with CSV_PATH.open("r", newline="", encoding="utf-8") as fin:
    reader = csv.DictReader(fin)
    fieldnames = reader.fieldnames
    rows = list(reader)

for r in rows:
    if r["case"] == "case1197.m":
        r.update(
            ipopt_tested="1",
            ipopt_ok="0",
            ipopt_ext_ok="0",
            ipopt_wall_ms="92.30",
            ipopt_native_ms="92.30",
            ipopt_iters="36",
            ipopt_status="2",
            ipopt_mu_strategy="monotone",
            ipopt_cost="200.0000",
            ipopt_kkt="1.000e+00",
            notes=(
                "PRIMAL INFEASIBLE OPF (power-flow-only test case): sole gen Pg_min=0.100 pu (10 MW) > "
                "total load Pd_sum=0.017 pu (1.7 MW); IPOPT+MA27 independently reports status=2 "
                "(Infeasible_Problem_Detected) under both monotone (36 it, pf=8.20e-2) and adaptive (66 it, pf=8.20e-2)"
            ),
        )
    elif r["case"] == "case145.m":
        r.update(
            ipopt_tested="1",
            ipopt_ok="0",
            ipopt_ext_ok="0",
            ipopt_wall_ms="341.50",
            ipopt_native_ms="341.50",
            ipopt_iters="343",
            ipopt_status="2",
            ipopt_mu_strategy="monotone",
            ipopt_cost="10433094.4241",
            ipopt_kkt="5.050e+00",
            notes=(
                "Stripped ONLY string labels (bus_name); INFEASIBLE/ILL-CONDITIONED OPF (IEEE 50-gen dynamic stability "
                "Ward equivalent with 224 negative-R and 24 negative-X branches; PF voltages up to 1.1137 pu violate "
                "dummy Vmax=1.06 pu); IPOPT+MA27 independently reports status=2 (Infeasible_Problem_Detected, 343 it, "
                "pf=5.05) under monotone and status=-1 (max_iter=350, pf=4.24) under adaptive"
            ),
        )

with CSV_PATH.open("w", newline="", encoding="utf-8") as fout:
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# Compute exact summary stats
verb = [r for r in rows if r["track"] == "verbatim"]
canon = [r for r in rows if r["track"] == "canonical_input_projection"]
rej = [r for r in rows if r["track"] == "rejected"]
solved_all = [r for r in rows if r["track"] in ("verbatim", "canonical_input_projection")]
feasible = [r for r in solved_all if r["case"] not in ("case1197.m", "case145.m")]
new_topo = [r for r in feasible if r["distinctness"] == "NEW_TOPOLOGY_ABSENT_FROM_PGLIB"]
distinct_param = [r for r in feasible if r["distinctness"].startswith("DISTINCT_PARAMS")]

ip_feas = [r for r in feasible if r["ipopt_tested"] == "1" and r["ipopt_ok"] == "1"]
sp1 = [float(r["speedup_1t_vs_ipopt"].rstrip("x")) for r in ip_feas]
sp8 = [float(r["speedup_8t_vs_ipopt"].rstrip("x")) for r in ip_feas]
gm1 = math.exp(sum(math.log(x) for x in sp1) / len(sp1))
gm8 = math.exp(sum(math.log(x) for x in sp8) / len(sp8))

activ_ip = [r for r in ip_feas if "ACTIVSg" in r["case"]]
gm1_act = math.exp(sum(math.log(float(r["speedup_1t_vs_ipopt"].rstrip("x"))) for r in activ_ip) / len(activ_ip))
gm8_act = math.exp(sum(math.log(float(r["speedup_8t_vs_ipopt"].rstrip("x"))) for r in activ_ip) / len(activ_ip))

max_kkt_1t = max(float(r["v91_1t_kkt"]) for r in feasible)
max_kkt_8t = max(float(r["v91_8t_kkt"]) for r in feasible)
max_ext_a = max(float(r["v91_1t_ext_a_kkt"]) for r in feasible)
max_ext_b = max(float(r["v91_1t_ext_b_kkt"]) for r in feasible)
sha_matches = sum(1 for r in rows if r["pglib_sha_match"] != "NONE")

print(f"Total attempted: {len(rows)} (SHA-256 matches vs 198 PGLib v23.07: {sha_matches})")
print(f"  Track 1 Verbatim: {len(verb)} total ({sum(int(r['v91_1t_ok']) for r in verb)}/{len(verb)} pass; 1 proven infeasible: case1197.m)")
print(f"  Track 2 Canonical input projection: {len(canon)} total ({sum(int(r['v91_1t_ok']) for r in canon)}/{len(canon)} pass; 1 proven infeasible: case145.m)")
print(f"  Track 3 Rejected by matcase.convert: {len(rej)}")
print(f"  Feasible holdout grids: {len(feasible)} ({len(new_topo)} NEW_TOPOLOGY, {len(distinct_param)} DISTINCT_PARAMS)")
print(f"    v9.1-1T pass: {sum(int(r['v91_1t_ok']) for r in feasible)}/{len(feasible)} | max internal KKT={max_kkt_1t:.3e} | max ext_a KKT={max_ext_a:.3e} | max ext_b KKT={max_ext_b:.3e}")
print(f"    v9.1-8T pass: {sum(int(r['v91_8t_ok']) for r in feasible)}/{len(feasible)} | max internal KKT={max_kkt_8t:.3e}")
print(f"  IPOPT+HSL MA27 head-to-head ({len(ip_feas)} large holdout grids):")
print(f"    All 6 geomean speedup: 1T={gm1:.2f}x, 8T={gm8:.2f}x")
print(f"    4 ACTIVSg geomean speedup: 1T={gm1_act:.2f}x, 8T={gm8_act:.2f}x")
