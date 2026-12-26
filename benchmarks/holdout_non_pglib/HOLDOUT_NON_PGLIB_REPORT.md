# Non-PGLib Genuine Holdout Evaluation Report (`native-opf-v9.1`)

Date: 2026-12-25
Scope: Closes Adversarial Audit P1-8 ("No holdout: every network was exposed during development. Add non-PGLib grids.")
Artifacts:
- Full machine-readable results (all 65 attempted upstream files): `holdout_results.csv`
- Benchmark driver: `run_holdout_benchmark.py`
- Infeasibility diagnostic driver: `diagnose_nonconverged.py`
- Raw upstream files: `cases/` (65 files, unmodified)
- Canonical input-only projections (Track 2): `cases_canonical_input/` (15 files)

## 1. Provenance and Non-Overlap Verification

All 65 candidate networks were fetched directly from two pinned official public upstream repositories outside `pglib-opf`:

| Upstream Repository | Pinned Commit | Files Fetched |
| --- | --- | ---: |
| `MATPOWER/matpower` (`data/*.m`) | `a3a6d8241ef594244c93c14ea49e825c171c2e1b` | 60 |
| `lanl-ansi/PowerModels.jl` (`test/data/matpower/*.m`) | `a4dc99638e39855bf5bad8b220a6ad665862f366` | 5 |

Non-overlap checks against the entire 198-file PGLib-OPF v23.07 corpus (`src_v9/corpus.json`, commit `dc6be4b2f85c`):
- **SHA-256 overlap**: **0 / 65** files match any PGLib v23.07 file by SHA-256.
- **Topological and parametric distinctness** across the 35 feasible evaluated grids:
  - **17 grids have topologies `(nb, ng, ne)` completely absent from all 198 PGLib v23.07 files**, including `case_ACTIVSg25k.m` (25,000 buses, Northeast US synthetic), `case_ACTIVSg70k.m` (70,000 buses, Eastern US synthetic), `case_ACTIVSg10k.m`, `case_ACTIVSg2000.m`, `case_ACTIVSg500.m`, `case6468rte.m` through `case6515rte.m`, `case1888rte.m` through `case2868rte.m`, `case18.m`, `case9.m`, `pm_case9.m`, and `case6ww.m`.
  - **18 grids share `(nb, ng, ne)` with a PGLib base case but differ electrically** (`DISTINCT_PARAMS_VS_PGLIB`) in demands, costs, angle limits, and/or branch ratings (for example, raw MATPOWER `case13659pegase.m` and `case300.m` have zero thermally rated branches, whereas PGLib enforces ratings on every branch).
- **Zero warm-start leakage**: `native_opf.matcase.convert()` reads only static topology, demand, shunt, bound, and cost columns (`bus[:, 0:6]`, `bus[:, 11:13]`, `gen[:, 0]`, `gen[:, 3:5]`, `gen[:, 7:10]`, `branch[:, 0:6]`, `branch[:, 8:13]`, `gencost`). All solves started cold from `_transformer_start`.

## 2. Three-Track Honest Accounting (All 65 Attempted Grids)

To avoid hiding parser limitations behind preprocessing, every upstream file is classified into one of three tracks:

| Track | Definition | Attempted | Feasible OPF | `v9.1-1T` Dual-KKT Pass | `v9.1-8T` Dual-KKT Pass |
| --- | --- | ---: | ---: | ---: | ---: |
| **Track 1: Verbatim** | Unmodified upstream `.m` bytes accepted directly by `matcase.convert()` | 22 | 21 | **21 / 21** (21/22 incl. 1 infeasible) | **21 / 21** (21/22 incl. 1 infeasible) |
| **Track 2: Canonical input-only projection** | Upstream `.m` rejected verbatim only for string cell-array labels (`bus_name`, `genfuel`, `gentype`) and/or MATPOWER `savecase()` post-solve output columns (`bus[:,13:]`, `gen[:,21:]`, `branch[:,13:]`); zero electrical edits | 15 | 14 | **14 / 14** (14/15 incl. 1 infeasible) | **14 / 14** (14/15 incl. 1 infeasible) |
| **Track 3: Rejected by `matcase.convert()`** | Genuinely unsupported OPF features (`dcline`, PWL/Q costs, `Inf` bounds, 0 or 3 slack buses) or MATLAB executable syntax (`define_constants`, `sqrt`, `fixed = 0;`) | 28 | N/A | N/A (rejected before solve) | N/A (rejected before solve) |
| **Total** | | **65** | **35** | **35 / 35 (100.0%)** | **35 / 35 (100.0%)** |

Key observations:
- Every single one of the **35 feasible non-PGLib holdout grids** converged on the first cold pass (`cold*`, zero recovery escalations) for both `v9.1-1T` and `v9.1-8T`.
- Every converged solution passed **both independent external float64 KKT verifiers** with true unbounded non-slack voltage angles (`va_box_pi=False`) and MATPOWER unrated-branch semantics (`rateA == 0`):
  - Verifier A (`build/round4/audit_astra/source_audit.py`, complex current pullback behind ideal transformers, patched in memory for `va_box_pi=False`, `rateA >= 0`, `ang=(0,0)`): **35 / 35 PASS**, max KKT = **`9.462e-07`**.
  - Verifier B (`build/round4/audit_neon/verifier.py`, real trigonometric rectangular-admittance Lagrangian, `va_box_pi=False`): **35 / 35 PASS**, max KKT = **`9.462e-07`**.
- **Important parser finding (honest product limitation)**: `native_opf.matcase.parse()` rejects standard MATPOWER solved-case archives (17-col `bus`, 25-col `gen`, 21-col `branch`) and string metadata cell arrays (`mpc.bus_name`, `mpc.genfuel`, `mpc.gentype`) used by all Texas A&M `ACTIVSg` files and four Polish files (`case2736sp`..`case2746wop`). Extending the parser to ignore trailing post-solve output columns and non-electrical string cell arrays is a pure I/O fix that requires zero solver changes.

## 3. Head-to-Head Speedup Proof vs IPOPT 3.14.20 + HSL MA27 (6 Large Non-PGLib Grids)

Single-shot cold solves, unbounded `va` (`novabox`), `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, IPOPT configured with Coin-HSL Archive `libhsl.dll` (`ma27`, `mc19`, `tol=1e-6`, `compl_inf_tol=1e-11`, `bound_relax_factor=0.0`, `monotone`, fallback to `adaptive` quality-function if `monotone` fails). All 6 grids are dual-KKT verified (`ext_a_ok=1` and `ext_b_ok=1`) for both `native-opf-v9.1` and `IPOPT + HSL MA27`.

| Holdout Grid | Track | Distinctness vs PGLib | `nb` | `ng` | `ne` (`rated`) | `IPOPT+MA27` wall (ms) | `v9.1-1T` wall (ms) | `v9.1-8T` wall (ms) | Speedup `1T` | Speedup `8T` | Cost Diff vs IPOPT | `v9.1` KKT (Dual Ext) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `case_ACTIVSg2000.m` | Canon | NEW TOPOLOGY | 2,000 | 432 | 3,206 (3,206) | 639.1 | 31.2 | 26.6 | **20.50x** | **24.02x** | `-0.000000%` | `9.46e-07` |
| `case6495rte.m` | Verbatim | NEW TOPOLOGY | 6,495 | 681 | 9,019 (3,109) | 1,613.8 | 103.5 | 102.7 | **15.59x** | **15.72x** | `-0.000000%` | `5.35e-07` |
| `case_ACTIVSg10k.m` | Canon | NEW TOPOLOGY | 10,000 | 1,937 | 12,706 (10,244) | 2,475.8 | 144.1 | 69.6 | **17.18x** | **35.58x** | `-0.000000%` | `3.01e-07` |
| `case13659pegase.m` | Verbatim | DISTINCT PARAMS (`rated=0`) | 13,659 | 4,092 | 20,467 (0) | 7,673.5* | 202.3 | 112.7 | **37.94x** | **68.07x** | `+0.002062%` | `1.85e-07` |
| `case_ACTIVSg25k.m` | Canon | NEW TOPOLOGY (no 25k in PGLib) | 25,000 | 3,779 | 32,229 (23,330) | 8,760.2 | 590.6 | 250.4 | **14.83x** | **34.98x** | `-0.000000%` | `6.27e-07` |
| `case_ACTIVSg70k.m` | Canon | NEW TOPOLOGY (no 70k in PGLib) | 70,000 | 8,107 | 88,207 (68,617) | 41,750.4 | 3,391.9 | 1,631.3 | **12.31x** | **25.59x** | `-0.000000%` | `1.67e-07` |
| **Geomean (4 ACTIVSg)** | | | | | | | | | **15.92x** | **29.57x** | | |
| **Geomean (All 6)** | | | | | | | | | **18.34x** | **30.59x** | | |

\* On `case13659pegase.m`, IPOPT `monotone` did not converge cleanly and fell back to `adaptive` quality-function (`status=1`, 125 iters, `kkt=5.47e-06`), whereas `v9.1` solved directly in 42 cold iterations (`kkt=1.85e-07`).

## 4. Diagnosis of the 2 Non-Converged Evaluated Grids (Both Proven Primal-Infeasible)

Both non-converged grids in Tracks 1 and 2 are upstream MATPOWER power-flow/stability datasets whose OPF constraint boxes are mathematically infeasible, independently confirmed by `IPOPT 3.14.20 + HSL MA27`:

1. **`case1197.m`** (Track 1 Verbatim, `nb=1197, ng=1, ne=1196, rated=0`):
   - **Root cause**: Total active load across all 1,197 buses is `Pd_sum = 0.017 pu` (1.7 MW on 100 MVA base), while the single generator has `Pg_min = 0.100 pu` (10.0 MW). Active power balance is physically impossible (`Pg_min > 5.8 * Pd_sum`).
   - **Independent IPOPT+MA27 confirmation**: Reports `status=2` (`Infeasible_Problem_Detected`) under both `monotone` (36 iters, `pf=8.20e-02 pu`) and `adaptive` (66 iters, `pf=8.20e-02 pu`).
   - **`v9.1` behavior**: Attempted `cold92+recovery240` and exited cleanly with `None` (no false certificate).

2. **`case145.m`** (Track 2 Canonical, `nb=145, ng=50, ne=453, rated=58`):
   - **Root cause**: IEEE 50-generator dynamic transient stability Ward-equivalent reduction (`dd50cdf.txt`), containing **224 branches with negative resistance** and **24 branches with negative reactance**. Its own solved power-flow voltage profile reaches `Vm = 1.1137 pu` (bus 8), violating the file's dummy OPF voltage ceiling `Vmax = 1.06 pu`.
   - **Independent IPOPT+MA27 confirmation**: Reports `status=2` (`Infeasible_Problem_Detected`, 343 iters, `pf=5.05 pu`) under `monotone` and `status=-1` (`max_iter=350`, `pf=4.24 pu`) under `adaptive`.
   - **`v9.1` behavior**: Attempted `cold109+recovery240` and exited cleanly with `None` (no false certificate).

## 5. Complete Table of Evaluated Grids (Tracks 1 and 2: 37 Grids)

| Case | Repo | Track | Distinctness | `nb` | `ng` | `ne` (`rated`) | `1T` wall (ms) | `8T` wall (ms) | Path | Cost | Max Ext KKT | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `case5.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 5 | 5 | 6 (2) | 0.63 | 0.57 | `cold10` | 17,551.89 | `3.44e-07` | PASS |
| `case6ww.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 6 | 3 | 11 (11) | 0.71 | 0.70 | `cold7` | 3,143.97 | `5.87e-08` | PASS |
| `case9.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 9 | 3 | 9 (9) | 0.62 | 0.68 | `cold9` | 5,296.69 | `1.60e-08` | PASS |
| `pm_case9.m` | PowerModels | Verbatim | NEW_TOPOLOGY | 9 | 3 | 9 (9) | 0.74 | 0.58 | `cold9` | 347.70 | `4.00e-07` | PASS |
| `case14.m` | MATPOWER | Canon | DISTINCT_PARAMS | 14 | 5 | 20 (0) | 0.76 | 0.55 | `cold8` | 8,081.52 | `1.09e-08` | PASS |
| `case18.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 18 | 1 | 17 (0) | 0.60 | 0.51 | `cold4` | 237.20 | `5.40e-07` | PASS |
| `case24_ieee_rts.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 24 | 33 | 38 (38) | 0.78 | 0.65 | `cold10` | 63,352.20 | `1.10e-08` | PASS |
| `pm_case24.m` | PowerModels | Verbatim | DISTINCT_PARAMS | 24 | 33 | 38 (38) | 1.66 | 1.00 | `cold17` | 79,804.99 | `3.23e-07` | PASS |
| `case30.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 30 | 6 | 41 (41) | 0.94 | 0.73 | `cold12` | 576.89 | `2.68e-07` | PASS |
| `case_ieee30.m` | MATPOWER | Canon | DISTINCT_PARAMS | 30 | 6 | 41 (0) | 1.16 | 0.62 | `cold8` | 8,906.14 | `1.85e-07` | PASS |
| `case39.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 39 | 10 | 46 (46) | 0.88 | 0.71 | `cold12` | 41,864.18 | `5.65e-08` | PASS |
| `case57.m` | MATPOWER | Canon | DISTINCT_PARAMS | 57 | 7 | 80 (0) | 0.78 | 0.82 | `cold8` | 41,737.79 | `4.36e-07` | PASS |
| `case60nordic.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 60 | 23 | 88 (88) | 1.04 | 1.01 | `cold16` | 9,269.37 | `6.46e-09` | PASS |
| `case89pegase.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 89 | 12 | 210 (77) | 1.57 | 1.25 | `cold13` | 5,819.81 | `8.17e-07` | PASS |
| `case118.m` | MATPOWER | Canon | DISTINCT_PARAMS | 118 | 54 | 186 (0) | 1.17 | 1.11 | `cold12` | 129,660.69 | `6.22e-08` | PASS |
| `case145.m` | MATPOWER | Canon | NEW_TOPOLOGY | 145 | 50 | 453 (58) | 22.55 | 22.55 | `cold109+rec240` | N/A | N/A | INFEAS (IPOPT st=2) |
| `case_ACTIVSg200.m` | MATPOWER | Canon | DISTINCT_PARAMS | 200 | 38 | 245 (245) | 2.81 | 2.34 | `cold13` | 27,557.57 | `7.27e-07` | PASS |
| `case300.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 300 | 69 | 411 (0) | 2.24 | 2.29 | `cold17` | 719,725.10 | `5.62e-08` | PASS |
| `case_ACTIVSg500.m` | MATPOWER | Canon | NEW_TOPOLOGY | 500 | 56 | 597 (597) | 5.19 | 4.15 | `cold16` | 72,578.30 | `2.94e-07` | PASS |
| `case1197.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 1,197 | 1 | 1,196 (0) | 99.36 | 116.87 | `cold92+rec240` | N/A | N/A | INFEAS (IPOPT st=2) |
| `case1888rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 1,888 | 291 | 2,531 (2,076) | 100.38 | 101.80 | `cold139` | 59,840.37 | `1.60e-07` | PASS |
| `case1951rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 1,951 | 367 | 2,596 (2,099) | 21.61 | 19.93 | `cold27` | 81,737.68 | `8.03e-07` | PASS |
| `case_ACTIVSg2000.m` | MATPOWER | Canon | NEW_TOPOLOGY | 2,000 | 432 | 3,206 (3,206) | 31.18 | 26.61 | `cold24` | 1,228,892.08 | `9.46e-07` | PASS |
| `case2736sp.m` | MATPOWER | Canon | DISTINCT_PARAMS | 2,736 | 270 | 3,269 (3,269) | 22.57 | 22.84 | `cold19` | 1,308,015.00 | `1.93e-08` | PASS |
| `case2737sop.m` | MATPOWER | Canon | DISTINCT_PARAMS | 2,737 | 219 | 3,269 (3,269) | 22.76 | 25.90 | `cold19` | 777,727.68 | `3.81e-08` | PASS |
| `case2746wop.m` | MATPOWER | Canon | DISTINCT_PARAMS | 2,746 | 431 | 3,307 (3,307) | 20.45 | 22.69 | `cold17` | 1,208,258.50 | `5.54e-07` | PASS |
| `case2746wp.m` | MATPOWER | Canon | DISTINCT_PARAMS | 2,746 | 456 | 3,279 (3,279) | 28.33 | 27.54 | `cold19` | 1,631,707.93 | `1.05e-07` | PASS |
| `case2848rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 2,848 | 512 | 3,776 (2,231) | 37.45 | 34.55 | `cold29` | 53,022.03 | `1.83e-07` | PASS |
| `case2868rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 2,868 | 562 | 3,808 (2,281) | 25.83 | 25.48 | `cold23` | 79,794.68 | `6.13e-07` | PASS |
| `case6468rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 6,468 | 400 | 9,000 (2,313) | 78.01 | 77.85 | `cold28` | 86,829.02 | `8.79e-07` | PASS |
| `case6470rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 6,470 | 762 | 9,005 (3,110) | 100.11 | 103.66 | `cold30` | 98,345.49 | `6.76e-07` | PASS |
| `case6495rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 6,495 | 681 | 9,019 (3,109) | 103.49 | 102.68 | `cold35` | 106,283.37 | `5.35e-07` | PASS |
| `case6515rte.m` | MATPOWER | Verbatim | NEW_TOPOLOGY | 6,515 | 685 | 9,037 (3,131) | 80.61 | 84.67 | `cold31` | 109,804.24 | `4.45e-07` | PASS |
| `case_ACTIVSg10k.m` | MATPOWER | Canon | NEW_TOPOLOGY | 10,000 | 1,937 | 12,706 (10,244) | 144.08 | 69.58 | `cold31` | 2,485,898.75 | `3.01e-07` | PASS |
| `case13659pegase.m` | MATPOWER | Verbatim | DISTINCT_PARAMS | 13,659 | 4,092 | 20,467 (0) | 202.28 | 112.73 | `cold42` | 386,114.52 | `1.85e-07` | PASS |
| `case_ACTIVSg25k.m` | MATPOWER | Canon | NEW_TOPOLOGY | 25,000 | 3,779 | 32,229 (23,330) | 590.61 | 250.42 | `cold39` | 6,017,830.61 | `6.27e-07` | PASS |
| `case_ACTIVSg70k.m` | MATPOWER | Canon | NEW_TOPOLOGY | 70,000 | 8,107 | 88,207 (68,617) | 3,391.89 | 1,631.34 | `cold57` | 16,439,499.83 | `1.67e-07` | PASS |

## 6. Complete Table of Rejected Upstream Files (Track 3: 28 Grids)

Every rejected file was declined deterministically by `native_opf.matcase.convert()` before any solver call (no silent fallbacks or crashes):

| Rejection Category | Count | Upstream Files | Exact Root Cause |
| --- | ---: | --- | --- |
| **Unbounded `Inf` / `-Inf` generator Q/P limits** | 8 | `case59.m`, `case1354pegase.m`, `case2383wp.m`, `case2869pegase.m`, `case3012wp.m`, `case3120sp.m`, `case3375wp.m`, `case9241pegase.m` | `mpc.gen` contains literal `Inf`/`-Inf` in `Qmax`/`Qmin` (or `Pmax`); `matcase.convert` enforces finite numeric tables (`invalid gen`) |
| **MATLAB executable script syntax (`idx_bus` / `define_constants` / expressions)** | 11 | `case22.m`, `case33bw.m`, `case69.m`, `case85.m`, `case94pi.m`, `case118zh.m`, `case136ma.m`, `case141.m`, `case533mt_hi.m`, `case533mt_lo.m`, `case8387pegase.m` | Calls `[PQ, PV, ...] = idx_bus;`, evaluates `50/3` or `135/sqrt(3)`, or assigns `fixed = 0;`; `matcase.convert` deliberately forbids MATLAB execution |
| **Piecewise-linear or reactive-power cost models** | 3 | `case30pwl.m`, `case30Q.m`, `pm_frankenstein_00.m` | `gencost` uses PWL `MODEL=1` or `2*ng` rows with reactive cost; `matcase.convert` requires convex polynomial active-power costs (`only P polynomial costs`) |
| **HVDC (`dcline`), storage, switches, or multi-interconnection islands** | 3 | `case_SyntheticUSA.m`, `case_RTS_GMLC.m`, `pm_case7_tplgy.m` | `case_SyntheticUSA.m` has `mpc.dcline` + 3 reference buses (Eastern/Western/ERCOT islands); `case_RTS_GMLC.m` has `mpc.dcline` + PWL costs (`MODEL=1`); `pm_case7_tplgy.m` has `dcline` + `storage` + `switch` |
| **Power-flow-only cases (missing `mpc.gencost`)** | 2 | `case4gs.m`, `case11kundur.m` | No `mpc.gencost` matrix present (`unsupported MATPOWER fields`) |
| **Missing reference bus** | 1 | `pm_case6.m` | Zero type-3 slack buses (`one reference bus required`) |
