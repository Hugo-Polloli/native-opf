# Native AC-OPF 1.0.0 Evaluation

25 December 2026. CPU only (AMD Ryzen 7 9800X3D, 8 physical cores / 16 threads, AVX-512F/VL/DQ+FMA, Windows 11, `rustc 1.100.0`). This is the standalone, source-available (`PolyForm Noncommercial 1.0.0`, NOT open source; see `LICENSE` and `THIRD_PARTY_NOTICES.md`), zero-SciPy `1.0.0` release (`version = "1.0.0"`, `numpy==2.4.6` only; no SciPy, PyTorch, Cargo crates, or external solver dependencies). Connectivity checking uses pure-Rust union-find (`connected_components`) and transformer initialization uses pure-Rust sparse SPD LDL^T (`transformer_start` / `transformer_start_standalone`, independently implemented, no source copied).

The solver, tests, benchmark harness and both external KKT verifiers were written by AI coding agents under Hugo Polloli's direction; no independent human has reproduced these results yet.

All `native-opf` timings measure end-to-end `Solver(grid, bounds[, anchor, nominal]).solve(demand)` (ordering, symbolic plan, initialization, all IPM attempts, post-convergence inertia check, and internal float64 audit), excluding MATPOWER parsing and external checks. All accepted points pass the package float64 audit (finite metrics, zero positive angle overrun, cancellation-free Fischer-Burmeister complementarity, general asymmetric 2x2 branch admittances, unbounded non-slack bus angles per MATPOWER/PowerModels, max residual and violation below `1e-5`; solver target `1e-6`) and were checked in the research harness by two independent float64 source-equation verifiers (`va_box_pi=False`). "198/198 verified" means 198 points satisfy first-order KKT conditions within `1e-5`, not a proof of global optimality or infeasibility.

## Zero-SciPy verification, multi-arch portability, and unit tests

- **Isolated NumPy-only environment:** `uv sync --frozen --offline` installs only `numpy==2.4.6` (`scipy` absent). All 16 Python unit tests (`native_opf.test`), all 10 Rust unit tests (`rustc --edition=2021 --test -Copt-level=3 native_opf/solver.rs` compiled under `-Ctarget-cpu=native` AVX-512, `-Ctarget-cpu=x86-64-v3` AVX2+FMA, and `-Ctarget-cpu=x86-64` scalar), the offline example (`native_opf.example`), and all 15 checks in `verify_v91_adversarial_suite.py` pass.
- **Controlled ISA ablations (5 pinned repeats, `0x4000` 1T / `0x5555` 8T):** The portable scalar fallback (`-Ctarget-cpu=x86-64`) matches SIMD costs and iteration counts identically and runs `1.5x-2.4x` slower than AVX2+FMA or AVX-512 at 1 thread (`1.4x-2.1x` slower at 8 threads). Median wall times across 4 flagship grids:
  - `6495_rte`: `193.0 ms` scalar / `130.6 ms` AVX2 / `128.0 ms` AVX-512 (`1.51x` at 1T); `199.0 / 132.3 / 128.2 ms` (`1.55x` at 8T).
  - `13659_pegase`: `337.6 ms` scalar / `224.6 ms` AVX2 / `219.0 ms` AVX-512 (`1.54x` at 1T); `131.8 / 93.3 / 91.3 ms` (`1.44x` at 8T).
  - `30000_goc`: `2,324.1 ms` scalar / `1,133.9 ms` AVX2 / `1,100.0 ms` AVX-512 (`2.11x` at 1T); `641.4 / 349.7 / 312.3 ms` (`2.05x` at 8T).
  - `78484_epigrids`: `9,000.8 ms` scalar / `3,887.9 ms` AVX2 / `3,742.7 ms` AVX-512 (`2.41x` at 1T); `2,477.4 / 1,687.1 / 1,687.6 ms` (`1.47x` at 8T).
- **SIMD, `fork()`, and C-ABI soundness hardening:** AVX-512 kernels are gated on `avx512f + avx512dq + fma` (zero AVX-512DQ instructions emitted on `-Ctarget-cpu=knl`), 256-bit kernels are gated on `avx2 + fma`, `ThreadPool` separates task payloads from synchronization atomics with panic drop-guards, `catch_unwind` isolation, and `std::process::id()` POSIX `fork()` sequential fallback, all `extern "C"` exports check null pointers, bounds, finiteness, poison handles on unwind, and wrap bodies in `catch_unwind`, and `test_thread_count_switch` exercises `8 -> 16 -> 8 -> 1` thread switching on a 5,184-bus 2D meshed grid (`par_bck=true`).
- **Physics and numerical fixes (including `1.0.0` audit closure):** Removed the artificial `va in [-pi, pi]` box clamp on non-slack buses (`pglib_opf_case30000_goc__api` converges to the true unbounded MATPOWER optimum `1,777,930.63` with 77 buses above `+pi`, `max|va| = 3.38223 rad`, dual external KKT `9.26e-7`), replaced the fast Schur 4x4 pivot path with exact complete-pivoting Bunch-Parlett `factor_4x4_sym`, fixed Gondzio MCC double-negative sign inversion, restored 3x `RECOVERY` centering (`0.45 * mu`) with fused single-backsolve assembly, added the `RECOVERY` residual-gated barrier floor (`res > 1e-3 && res > 10 * old_target`, solving `1888_rte` N-1 `cut=2106` at IPOPT's exact cost `$1,436,317.71`), and added a post-convergence unshifted Bunch-Parlett inertia check (`reg = 5e-4`) with monotone global-inertia saddle escape (fixing the `+$1,808` saddle on `9241_pegase__api` and the `+$185` saddle on `13659_pegase__api`).

## Nominal PGLib v23.07 coverage (`results/nominal.csv`)

One cold solve at the published load for each file in [PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3). API and SAD are variants of the same network identities; these are exposed regression tests, not unseen-network tests.

| Files | v8 accepted (recoveries) | v9 accepted (recoveries) | 1.0.0 accepted (recoveries) | Dual ext KKT verified | Max 1.0.0 KKT |
|---|---:|---:|---:|---:|---:|
| Base | 66/66 (1) | 66/66 (1) | 66/66 (0) | 66/66 | 8.81e-7 |
| API | 66/66 (1) | 66/66 (0) | 66/66 (0) | 66/66 | 9.35e-7 |
| SAD | 66/66 (4) | 66/66 (1) | 66/66 (0) | 66/66 | 9.43e-7 |
| Total | 198/198 (6) | 198/198 (2) | 198/198 (0) | 198/198 | 9.43e-7 |

- In the standalone NumPy-only `pglib.py` verification (`OPF_THREADS=8`, `results/nominal.csv`), `1.0.0` passed `198/198` (`0` recoveries, `3` scale-invariant high-price recenters matching v8, max KKT `9.427e-7`, `21.42 s` total wall time vs `32.00 s` in v9).
- In the paired interleaved nominal sweep against v8 (`198/198` dual externally verified with `va_box_pi=False`, `58/58` corruption checks rejected across the three 30,000-bus GOC variants and `78484_epigrids`), total wall time dropped from `113.83 s` (`v8`) to `45.32 s` (`1.0.0-1T`, `2.51x` wall / `1.63x` geomean) and `20.58 s` (`1.0.0-8T`, `5.53x` wall / `1.93x` geomean).
- **Saddle escape verification:** `9241_pegase__api` escapes the `+$1,808` saddle (`$7,069,668.74`) to `$7,067,870.02` (`-0.00003%` vs v8's `$7,067,871.97`, KKT `5.22e-7`); `13659_pegase__api` escapes its saddle (`$9,385,896.32`) to `$9,385,711.45` (`-0.00190%` vs v8, `-$184.87` cheaper); `1803_snem__api` reaches `$80,239.60` (matching v8). Across all 198 nominal files, the maximum positive cost delta vs `v8` is now `+0.00014%` (`$1.82` on `2848_rte__sad`).

## Four exposed stressed panels (`results/panels.csv`)

Four historical 22-file panels (`release`, `v4`, `v5`, `v6`) at load scales `1.0`, `1.015`, and `1.03` (each using its own `0.98` seed).

- **Standalone dual-verified sweep (`results/panels.csv`, `OPF_THREADS=8`):** `88/88` seeds accepted, `396/528` requests accepted (`198/264` cold, `198/264` warm), matching v8 acceptance identically with `0` dual external verifier failures (max KKT `1.084e-6`, `14.96 s` cold wall vs `19.83 s` in v9, `16.94 s` warm wall vs `21.59 s` in v9). The remaining 132 requests were also rejected by v8 and archived IPOPT.
- **Paired interleaved sweep against v8:** Cold all-264 wall dropped from `34.62 s` (`v8`) to `16.21 s` (`1.0.0-1T`, `2.14x`) and `14.85 s` (`1.0.0-8T`, `2.33x`); warm all-264 wall dropped from `37.95 s` (`v8`) to `18.62 s` (`1.0.0-1T`, `2.04x`) and `16.86 s` (`1.0.0-8T`, `2.25x`). Accepted cold p95 dropped from `348.38 ms` (`v8`) to `96.17 ms` (`1.0.0-8T`); accepted warm p95 dropped from `223.65 ms` (`v8`) to `89.96 ms` (`1.0.0-8T`).

## Flagship SOTA benchmark (6 large PGLib grids, 5 pinned repeats)

Six flagship PGLib grids (`6,495` to `78,478` active buses), median of 5 pinned interleaved repeats (`0x4000` 1T physical core / `0x5555` 8 physical cores, `ABOVE_NORMAL` priority), true unbounded `va` (`novabox`) on every solver, zero Julia/CUDA GC inside `wall_ms`, per-grid cuDSS warmup, and dual external float64 KKT verification (`va_box_pi=False`, tolerance `1e-5`). External baselines use best-tuned options: compiled Rust-callback IPOPT 3.14.20 + Coin-HSL MA27 (`MC19` scaling; `adaptive` quality-function on `20758_epigrids`, `monotone` elsewhere), Julia 1.12.7 ExaModelsPower 0.4.8 + MadNLP 0.12.1 + HSL MA27 (`AugmentedPreset` + `QualityFunctionUpdate` on 5 grids, `monotone` on `78484`, `tol=1e-8`), and MadNLP 0.12.1 + NVIDIA cuDSS 1.0.0 on RTX 3070 8GB (`CondensedPreset`, `tol=1e-8`). `native-opf 1.0.0` was verified `60/60` dual-external KKT across all 6 grids x 5 repeats x (8T, 1T) with identical iteration counts and costs to 10+ digits (timings of that rerun are listed under the table). Coin-HSL binaries are used strictly in local benchmark runs and are never distributed.

| Grid (`nb`) | `native-opf 8T` med wall (ok) | `native-opf 1T` med wall (ok) | `IPOPT + MA27` med wall (ok) | `MadNLP + MA27` med wall (ok) | `MadNLP + cuDSS` t8 med wall (ok) | `8T` vs `IPOPT` / `MadMA27` / `cuDSS t8` |
|---|---:|---:|---:|---:|---:|---:|
| `6495_rte` (6,495) | 145.3 ms (5/5) | 134.4 ms (5/5) | 1,762.6 ms (5/5) | 3,593.0 ms (5/5) | 2,361.4 ms (5/5) | 12.1x / 24.7x / 16.2x |
| `13659_pegase` (13,659) | 88.4 ms (5/5) | 216.2 ms (5/5) | 5,004.5 ms (5/5) | 7,817.0 ms (5/5) | 4,282.1 ms (5/5) | 56.6x / 88.4x / 48.4x |
| `20758_epigrids` (20,758) | 200.2 ms (5/5) | 353.1 ms (5/5) | 13,054.3 ms* (5/5) | 9,379.0 ms (5/5) | 2,593.1 ms (5/5) | 65.2x / 46.9x / 13.0x |
| `24464_goc__sad` (24,464) | 494.0 ms (5/5) | 1,129.1 ms (5/5) | 15,900.8 ms (5/5) | 16,058.1 ms (5/5) | 4,929.7 ms (5/5) | 32.2x / 32.5x / 9.98x |
| `30000_goc` (30,000) | 511.8 ms (5/5) | 1,250.0 ms (5/5) | FAIL 89.8 s (0/5) | 34,494.1 ms (5/5) | 10,962.4 ms** (opt basin) | FAIL / 67.4x / 21.4x |
| `78484_epigrids` (78,478) | 2,042.4 ms (5/5) | 4,217.5 ms (5/5) | 104,479.2 ms (5/5) | 83,390.7 ms (5/5) | 13,780.9 ms (5/5) | 51.2x / 40.8x / 6.75x |

- `*` On `20758_epigrids`, `IPOPT + MA27` (`adaptive-qf`) converged to a `+0.82%` higher stationary point (`2,640,136.04` vs `2,618,635.69` found by `native-opf`, `MadNLP + MA27`, and `MadNLP + cuDSS`).
- `**` On `30000_goc`, `MadNLP + cuDSS` (`Cond+QF+novabox+t8`) hit `MAXIMUM_ITERATIONS_EXCEEDED` on `5/5` repeats (median `17.40 s`), and `Cond+QF+vabox_pi+t8` converged `1/5` (median `14.16 s`). The table uses the faster optimal-basin reference (`10.96 s`, `2/2` verified at `$1,142,331.73`, `21.4x` vs `8T`) to avoid inflating speedups from failed or suboptimal basins.
- Across the solved flagship grids, geometric-mean speedups of `8T` (`1T`) are `37.5x` (`20.8x`) over `IPOPT + MA27` (5 grids), `45.7x` (`24.2x`) over `MadNLP + MA27` (6 grids), and `14.7x` (`8.17x`) over `MadNLP + cuDSS` (5 novabox-solved grids; `6-grid sum: 3.482 s vs 38.91 s = 11.2x`).

### Provenance of the flagship rows

The published `native-opf` medians in this table come from the interleaved v9.1 session (v9.1 is the pre-release label of the `1.0.0` solver). Its per-repeat `native-opf` rows were overwritten; only their summary statistics survive, in `results/final_5rep_summary.json`. All per-repeat rows of the three baselines survive in `results/flagship_5rep.csv`. The `native-opf` rows now in `results/flagship_5rep.csv` (arms `v91_8t` and `v91_1t`, run id `v100_20261225T234821Z`) and in `results/flagship_v100_5rep.csv` are a later rerun of `1.0.0` that shared the CPU with another benchmark and is slower on several grids.

Median of 5 repeats, ms:

| Grid | 8T published | 8T rerun in CSV | 1T published | 1T rerun in CSV |
|---|---:|---:|---:|---:|
| `6495_rte` | 145.3 | 135.8 | 134.4 | 133.4 |
| `13659_pegase` | 88.4 | 104.4 | 216.2 | 237.6 |
| `20758_epigrids` | 200.2 | 195.8 | 353.1 | 441.5 |
| `24464_goc__sad` | 494.0 | 455.7 | 1,129.1 | 1,318.8 |
| `30000_goc` | 511.8 | 499.8 | 1,250.0 | 1,507.9 |
| `78484_epigrids` | 2,042.4 | 2,553.8 | 4,217.5 | 5,637.5 |

As an extra check, one cold pass of the released package on 26 December 2026 (automatic threading, no CPU pinning, machine in use, no per-run file kept) took 130 ms on `6495_rte`, 94 ms on `13659_pegase`, 141 ms on `20758_epigrids`, 375 ms on `30000_goc` and 1,845 ms on `78484_epigrids`, with the published costs.

The `10.96 s` cuDSS reference for `30000_goc` is the mean of two verified runs (`11.49 s` and `10.44 s`) from the earlier v9 session, rows `madnlp_cudss` in `results/results_v9_sota_flagship.csv`. Unlike the other entries in the table, those runs used a `[-pi, pi]` angle box, which is inactive at that optimum, and their timer included Julia garbage collection.

## French RTE N-1 contingency screening (`1.0.0`)

Top 100 most loaded non-bridging lines per network, warm-started from the intact N-0 base case across 8 single-threaded physical-core workers, with 100% dual external float64 KKT verification on exact per-contingency MATPOWER files:

- **`1888_rte` (1,888 buses, 2,531 lines):** **`98/100`** converged and dual-ext KKT verified (`0` failures, max KKT `9.93e-7`) in **`1.01 s`** parallel screening (`98.9 cont/s`; `1.05 s` end-to-end). With the `1.0.0` recovery barrier gate, `cut=2106` (previously the sole IPOPT gap) now converges to IPOPT's exact optimal cost `$1,436,317.71` (`kkt = 8.27e-7`).
- **`6495_rte` (6,495 buses, 9,019 lines):** `56/100` converged and dual-ext KKT verified (`0` failures, max KKT `9.68e-7`) in `7.49 s` parallel (`13.4 cont/s`, `7.28x` parallel scaling).

## Non-PGLib holdout (`results/holdout_non_pglib.csv`)

65 network files from two pinned upstream repositories outside PGLib-OPF (60 from `MATPOWER/matpower`, 5 from `lanl-ansi/PowerModels.jl`), run with the v9.1 pre-release build:

- 28 files were rejected by the parser before any solve.
- 2 files (`case1197.m`, `case145.m`) are infeasible as OPF problems; IPOPT + MA27 does not solve them either.
- 35 of 35 feasible networks were solved at 1 and 8 threads and passed both external verifiers. 21 were read verbatim; 14 needed string label fields and/or post-solve output columns stripped, with no electrical edits.
- 17 of the 35 have `(nb, ng, ne)` dimensions absent from PGLib v23.07. The other 18 share dimensions with a PGLib case but differ in parameters.

Details, the rejection reasons and the IPOPT timings on six large grids are in [`benchmarks/holdout_non_pglib/HOLDOUT_NON_PGLIB_REPORT.md`](benchmarks/holdout_non_pglib/HOLDOUT_NON_PGLIB_REPORT.md). `results/holdout_fetch_manifest.json` records URLs and SHA-256 hashes for 46 of the 65 files; the CSV records a hash for every file.

## Archived v9.0 unseen 14-grid MUMPS benchmark (`results/unseen_14.csv`)

Retained from the v9.0 evaluation for continuity: 14 disjoint-identity PGLib v23.07 networks (`30` to `13,659` buses) at load scales `0.97` and `1.02` (`46/56` accepted across `v9-1T`, `v9-8T`, `v8`, and `IPOPT (MUMPS+METIS)`; `44/56` for `MadNLP (MUMPS)`), where `v9-8T` achieved `41.6x-43.1x` wall speedup over `IPOPT (MUMPS+METIS)` and `55.4x-57.5x` over `MadNLP (MUMPS)`.

## Distribution contents

The `native-opf-1.0.0.zip` archive contains the source package (`native_opf/`), `pglib.py`, `corpus.json`, `pyproject.toml`, `uv.lock`, `LICENSE` (source-available `PolyForm Noncommercial 1.0.0`, NOT open source), `THIRD_PARTY_NOTICES.md`, `README.md`, `RESULTS.md`, `SHA256SUMS`, the paper (`paper/`), the result files (`results/`) and the benchmark scripts and verifiers (`benchmarks/`). No network files, Coin-HSL source or binaries, or third-party solver libraries are included.
