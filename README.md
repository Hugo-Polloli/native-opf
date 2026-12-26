# Native AC optimal power flow

Version 1.0.0 is a source-available release (`PolyForm Noncommercial 1.0.0`, NOT open source; see [LICENSE](LICENSE)) for continuous, single-period AC optimal power flow on one connected network. A Python interface calls a sparse Rust solver on the CPU. NumPy is the only Python runtime dependency (zero SciPy, PyTorch, or external solver dependencies). The release includes a literal PGLib MATPOWER reader with pure-Rust connectivity checking, pure-Rust sparse transformer initialization, an independent float64 KKT audit, and a small offline example.

The solver, tests, benchmark harness and both external KKT verifiers were written by AI coding agents under Hugo Polloli's direction. No independent human has reproduced the results yet.

Read [the paper (PDF)](paper/native-opf-1.0.0-paper.pdf) (source in [`paper/`](paper/)) and [the evaluation](RESULTS.md) for the exposed 198-file nominal sweep, the four historical stressed panels, the 5-repeat pinned flagship SOTA comparison against tuned IPOPT + HSL MA27, MadNLP + HSL MA27, and MadNLP + cuDSS, the ISA ablation study, the 14-grid unseen-network benchmark, the non-PGLib holdout, and the French RTE N-1 contingency screening benchmark. In the flagship comparison the tolerances differ: `native-opf` stops at `1e-6` and is accepted at `1e-5`, while MadNLP runs at `tol=1e-8` (the fairness subsection of the paper explains why). The benchmark scripts are published for inspection in [`benchmarks/`](benchmarks/). The solver can return a more expensive stationary point or fail to find any point. Neither outcome establishes global optimality or infeasibility.

## Build and test

Use Python 3.12, uv, `rustc` (Rust 2021 edition; MSRV `>= 1.89.0` when targeting AVX-512 because stable `std::arch::x86_64` AVX-512 intrinsics stabilized in Rust 1.89, or `>= 1.79.0` for scalar/AVX2+FMA builds), and a system linker. Run these commands in the extracted directory. The first sync needs access to the pinned NumPy package or a populated uv cache. By default `build.py` compiles with `-Ctarget-cpu=native`; set `OPF_TARGET_CPU` (for example `OPF_TARGET_CPU=x86-64-v3` for AVX2+FMA or `OPF_TARGET_CPU=x86-64` for portable scalar) to override the target CPU. AVX-512 kernels are strictly gated on `avx512f + avx512dq + fma`, and 256-bit kernels are gated on `avx2 + fma`. Note that the portable scalar fallback (`OPF_TARGET_CPU=x86-64`) is numerically consistent with the SIMD builds (matching costs and iteration counts) and runs 1.5x-2.4x slower than AVX2+FMA or AVX-512 builds at 1 thread across 6,495 to 78,478 buses (1.4x-2.1x slower at 8 threads). Rebuild on every target machine. No Cargo dependencies, SciPy, or external optimization software are required.

~~~sh
uv sync --frozen
uv run --no-sync python -B native_opf/build.py
uv run --no-sync python -B -m native_opf.test
uv run --no-sync python -B -m native_opf.example
~~~

The example sends power from a cheaper generator to a more expensive one. Its angle limit binds. The expected active dispatch is approximately 0.55102 and 0.44898 per unit. To test the thread pool (including panic isolation), connectivity check, standalone transformer start, exact 4x4 symmetric pivot factorization, SIMD trigonometry, SYRK kernel parity, and supernodal factorization separately, compile and run:

~~~sh
rustc --edition=2021 --test -Copt-level=3 -Ctarget-cpu=native native_opf/solver.rs -o unit
./unit
~~~

## Solve a case

~~~python
from pathlib import Path
from native_opf import Solver, convert

grid, bounds, demand, rows = convert(Path("pglib_opf_case118_ieee.m").read_bytes())
anchor, audit, attempts = Solver(grid, bounds).solve(demand)
if anchor is None:
    raise RuntimeError((audit, attempts))

plan = Solver(grid, bounds, anchor, demand)
point, audit, attempts = plan.solve(demand * 1.015)
if point is not None:
    print(audit["cost"], audit["kkt"], point.x[:grid.nb])
else:
    print("No accepted point", attempts)
~~~

`convert` reads numeric MATPOWER v2 tables without executing MATLAB. It supports the PGLib format used here, convex polynomial active generation costs through degree two (`c2 >= 0`), fixed taps and shifts, and one reference bus. It filters offline devices, preserves active row order, excludes fixed generators (`pg_min == pg_max`) from `cost_scale`, and rejects unsupported extensions, concave quadratic costs, bus IDs above `2^53`, self loops, and islands (via the native Rust union-find connectivity check). The metadata includes original bus IDs and zero-based bus, branch, and generator row indices. Keep the grid, bounds, and anchor immutable. Rebuild the plan after any change to the network. The reference angle is zero and non-slack bus angles are unbounded per MATPOWER/PowerModels (matching true unbounded AC-OPF solutions such as `pglib_opf_case30000_goc__api`). Voltages and powers use per unit, angles use radians. Each branch angle bound applies to the sending angle minus the receiving angle before the phase shift.

Demand concatenates active and reactive bus loads. The point's `x` concatenates voltage magnitudes, bus angles, generator active powers, and generator reactive powers. Multiply generator powers by `grid.base_mva` for MW and MVAr. `lam_x` follows the same order (with zero angle box multipliers on unbounded non-slack buses). `lam_g` contains active and reactive balance multipliers followed by the two ends of rated branches. `angle` contains signed angle multipliers. Multipliers refer to the objective divided by `grid.cost_scale`. The reported cost is unscaled. On nearly lossless branches where both thermal limits bind simultaneously, or across identical parallel circuits, individual branch-end or circuit multipliers are not unique; use the sum (`MU_SF + MU_ST`, or the sum over parallel branches). Use the returned audit to identify the accepted point. Attempts are chronological, including rejected trials.

## Numerical policy and threading

The Rust kernel eliminates generator and limit variables locally, orders buses by FIFO-bucketed greedy minimum fill with elimination-tree postorder, and factors a sparse symmetric indefinite system of four unknowns per bus using supernodal 4x4 block LDL^T with exact complete-pivoting 4x4 symmetric Bunch-Parlett pivots and hoisted AVX-512F+DQ+FMA / AVX2+FMA kernels. Both thermal limits on a branch share a coupled update.

- **Threading (`OPF_THREADS`) and `fork()` safety:** By default, the solver detects SMT threads per physical core via x86 CPUID (defaulting to 1 on non-SMT/non-x86 CPUs so physical cores are not halved) and uses adaptive physical-core parallelism (`n < 5,000`: 1 thread; `5,000 <= n < 15,000`: up to 4 threads; `n >= 15,000`: up to 8 threads). Set `OPF_THREADS=1` for strict single-threaded execution or when running external process-level contingency parallelism. The global thread pool records its initializing process ID (`std::process::id()`) and automatically falls back to sequential execution in POSIX `fork()` child processes rather than spinning on parent worker threads. When using Python `multiprocessing`, construct `Solver` instances after `fork()` or use the `spawn` start method so a child never inherits a locked per-handle `_lock` from a concurrent thread.
- **C-ABI caller invariants:** All exported `extern "C"` functions (`order`, `connected_components`, `create`, `destroy`, `transformer_start`, `transformer_start_standalone`, `solve`) validate null pointers, array indices, and float finiteness, mark poisoned handles on unwind, and isolate panics with `catch_unwind`. Because C pointers do not carry allocation sizes, external FFI callers must guarantee two invariants: (1) every input/output buffer is properly aligned, non-overlapping where mutable, and at least as long as the caller-supplied dimensions (`n` buses, `m` branches, `g` generators, `steps + 1` elements for `trace`, and `m` rows for `limits` when non-null); and (2) no concurrent calls (`solve`, `transformer_start`, `destroy`) are issued on the same raw `Grid` handle (`*mut Grid` / `*const Grid`), because the handle owns mutable solver workspaces. The Python `Solver` wrapper enforces both invariants via array shape checks and a per-handle `threading.Lock`.
- **Initialization:** A warm start is eligible for 64 steps when the total active load changes by at most 12% of the anchor total. A cold start wraps transformer phase shifts to `(-pi, pi]` and fits transformer ratios and phase shifts via a pure-Rust sparse SPD LDL^T solve reusing the elimination plan (cached on `Solver`), with a standalone Rust SPD entry point in `start.py` and automatic flat-start fallback on degenerate inputs.
- **Interior-point schedule, recovery barrier gate, and saddle escape:** Cold attempts use Mehrotra predictor-corrector with one-sided lower-only Gondzio multiple centrality corrections (`dt >= 0`, guarded against double-negative sign inversion), lazy local 4x4 pivot inertia control, exact unperturbed Newton polish inside the local basin (`err <= 1e-2`), and early handoff to a 240-step monotone central-path recovery attempt with fused single-backsolve centering (`0.45 * mu`), local primal regularization, global inertia checks, and a residual-gated barrier floor (`res > 1e-3 && res > 10 * old_target`) that prevents premature barrier collapse on tight-feasibility outages. After a non-recovery solve converges, one unshifted Bunch-Parlett inertia factorization at `reg = 5e-4` counts negative pivots; if negative pivots exceed `2n`, a monotone global-inertia restart runs from the initial start and the solver keeps whichever converged KKT point achieves strictly lower objective cost (escaping saddle points such as `9241_pegase__api` and `13659_pegase__api` without rejecting already-converged points). A scale-invariant high-price safeguard (`max(|lam_p|) > 1e3 * max(median(|lam_p|), 1.0)`) can also run a 64-step recenter attempt and audits the lower-cost candidate first.

The package audit reconstructs complex terminal powers from the general asymmetric 2x2 branch admittance matrices `(Gff, Bff, Gft, Bft, Gtf, Btf, Gtt, Btt)` and checks power balance, both thermal limits, box and angle constraints, stationarity, and cancellation-free Fischer-Burmeister complementarity. A returned point requires finite metrics, zero positive angle overrun, and maximum checked residual and violation below `1e-5`. The stationarity check uses the scaled objective and omits fixed coordinates. Treat these tolerances as numerical tests. They certify first-order KKT satisfaction within tolerance, not global optimality, dynamic security, or switching guarantees.

## Reproduce the nominal sweep

Obtain the [pinned PGLib-OPF snapshot](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3) separately with original line endings. The archive contains file hashes and results only. The runner checks each Git blob ID and writes a new CSV, flushing after each case.

~~~sh
uv run --no-sync python -B pglib.py /path/to/pglib-opf nominal.csv
uv run --no-sync python -B pglib.py /path/to/pglib-opf api30k.csv --case pglib_opf_case30000_goc__api
~~~

The runner uses the included audit. The two external verifiers, the benchmark scripts and the wrappers for the control solvers are in [`benchmarks/`](benchmarks/); they do not run out of the box. The CSV time includes plan construction, all attempts, and the package audit. It excludes parsing and compilation. Floating-point trajectories and timings can vary by machine.

## Third-party algorithm attributions and license

- Polynomial coefficients in `sincos_batch8` (`native_opf/solver.rs`) are derived from Sun Microsystems `fdlibm` (1993, `k_sin.c` / `k_cos.c`), permissible for reuse with attribution (full notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- The standalone scalar sparse LDL^T routine (`solve_laplacian_2rhs_standalone`) is independently implemented, no source copied, following Tim Davis, ACM TOMS Algorithm 849 (2005) and *Direct Methods for Sparse Linear Systems* (SIAM, 2006).

**License:** `native-opf` is **source-available** under the **PolyForm Noncommercial License 1.0.0** (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`, **NOT** an OSI-approved open-source license). Academic research, benchmarking, personal study, and noncommercial evaluation are permitted under [LICENSE](LICENSE); commercial use requires a separate commercial license from the copyright holder (`Copyright (c) 2026 Hugo Polloli`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices and algorithm attributions.
