# Benchmark scripts

These scripts are published as run, for inspection. The only edits are path and wording scrubs: the hardcoded research root is replaced by the `OPF_LAB_ROOT` environment variable, and line endings are LF. They expect the authors' research directory layout under `OPF_LAB_ROOT` (for example `v9_moonshot/`, `v9_moonshot/src_v9/`, `build/round4/`, `build/round9/`), which differs from the layout of this repository. They also need separately obtained PGLib-OPF v23.07 files, Ipopt, Julia 1.12.7 with its packages, a CUDA GPU for cuDSS, and a licensed Coin-HSL binary. They do not run out of the box. Some use Windows-only APIs for CPU pinning and DLL loading.

The solver, tests, these scripts and both verifiers were written by AI coding agents under Hugo Polloli's direction. No independent human has reproduced the results.

File names with `v91` refer to the pre-release label of the `1.0.0` solver.

## Scripts, outputs and tables

| Script | Output in `results/` | Used for |
|---|---|---|
| `bench_final_5rep.py --only flagship` | `flagship_5rep.csv` | Flagship table in `RESULTS.md`; same-host table in the paper (see provenance below) |
| `bench_final_5rep.py --only summary` | `final_5rep_summary.json` | Medians and speedups of the flagship table; summaries of the three rows below |
| `bench_final_5rep.py --only n1` | `rte_n1_v91.csv` | French RTE N-1 section |
| `bench_final_5rep.py --only ablations` | `ablations_v91.csv` | ISA ablation figures |
| `bench_final_5rep.py --only unseen14` | `unseen14_v91.csv` | v9.1 rerun of the 14 unseen-identity PGLib grids; not the archived v9.0 table in `RESULTS.md` |
| no published script | `flagship_v100_5rep.csv` | `1.0.0` rerun rows; rerun table under the flagship section |
| `bench_sota_v91_clean.py` | `results_v91_sota_clean.csv` | Earlier v9.1 session with baselines and solver not interleaved; not used in `RESULTS.md` tables |
| `bench_sota.py --flagship` | `results_v9_sota_flagship.csv` | Source of the `10.96 s` cuDSS reference on `30000_goc` |
| `bench_unseen_14.py` | `unseen_14.csv` | Archived v9.0 unseen 14-grid section; also holds the shared IPOPT loading code |
| `holdout_non_pglib/run_holdout_benchmark.py` | `holdout_non_pglib.csv` | Non-PGLib holdout section |
| `holdout_non_pglib/fetch_and_inspect.py` | `holdout_fetch_manifest.json` | Holdout file provenance |

Other files: `bench_dev.py` (solver and verifier loading), `bench_hsl_ma27.py` and `bench_ipopt.py` (earlier MA27 and MUMPS comparisons; their CSVs are not published), `demo_rte_n1.py` (earlier N-1 screening), `sota_julia/` (MadNLP workers and Julia environment), and the remaining `holdout_non_pglib/` scripts and report (diagnostics and the holdout write-up). `results/nominal.csv` and `results/panels.csv` use the runner and audit shipped at the repository root; the paired sweeps against `v8` have no script or data here.

## Provenance of the flagship data

The published `native-opf` medians come from the interleaved v9.1 session. Its per-repeat `native-opf` rows were overwritten; only the summary statistics survive in `final_5rep_summary.json`. All baseline per-repeat rows survive in `flagship_5rep.csv`. The `native-opf` rows now in `flagship_5rep.csv` and `flagship_v100_5rep.csv` are a later rerun of `1.0.0` that shared the CPU with another benchmark and is slower on several grids (`78484_epigrids`, 8 threads: 2,554 ms against 2,042 ms published). The step that merged those rows into `flagship_5rep.csv` is not part of the published scripts.

## Verifiers

`verifiers/source_audit.py` and `verifiers/verifier.py` are the two external float64 KKT verifiers as stored. The benchmark scripts patch them in memory before use, among other things to remove the `[-pi, pi]` box on non-slack voltage angles and to accept isolated buses and `areas` tables. The holdout script applies further patches. Read the replacement calls in the loading functions of each script to see the code that actually ran.

## IPOPT wrapper

`ipopt_wrapper/ipopt_acopf.rs` is the source of the Rust callback library that drives `libipopt-3`. Its hash matches the build record of the DLL used by `bench_ipopt.py`. The other scripts load a later-built copy of the DLL for which no source hash was recorded.

## Not included

Coin-HSL source or binaries, network `.m` files, compiled libraries, and local Julia preferences.
