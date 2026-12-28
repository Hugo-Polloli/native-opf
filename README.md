# Native OPF

Native OPF solves continuous, single-period AC optimal power flow on a connected grid. Load a MATPOWER case in Python, solve it on the CPU with a sparse Rust interior-point solver, then reuse the network plan as demand changes.

[Quickstart](#quickstart) Â· [Python](#solve-a-matpower-case) Â· [Benchmarks](#cold-solves-on-six-pglib-grids) Â· [Evaluation](RESULTS.md) Â· [Paper (PDF)](paper/native-opf-1.0.0-paper.pdf) Â· [PolyForm Noncommercial 1.0.0](LICENSE)

## Quickstart

From the repository root, with uv, Python 3.12, stable Rust and a system linker installed, run the bundled [two-bus example](native_opf/example.py). NumPy is the only Python runtime dependency.

```sh
uv sync --frozen
uv run --no-sync python -B native_opf/build.py
uv run --no-sync python -B -m native_opf.example
```

The cheaper generator supplies about 55.1 MW of the 100 MW load. The line reaches its angle limit, so the local generator supplies the remaining 44.9 MW.

## Cold solves on six PGLib grids

Native OPF passed the first-order KKT checks on [198 of 198 PGLib files](results/nominal.csv) at published demand. The table shows median wall time in milliseconds over five cold runs per configuration on an AMD Ryzen 7 9800X3D.

| PGLib case | [Native OPF, 1 thread](results/flagship_v100_5rep.csv) | [Native OPF, 8 threads](results/flagship_v100_5rep.csv) | [IPOPT + MA27](results/flagship_5rep.csv) | [MadNLP + MA27](results/flagship_5rep.csv) |
|---|---:|---:|---:|---:|
| `6495_rte` | 133.37 | 135.78 | 1,762.61 | 3,592.99 |
| `13659_pegase` | 237.65 | 104.42 | 5,004.49 | 7,817.03 |
| `20758_epigrids` | 441.54 | 195.80 | 13,054.34 | 9,379.03 |
| `24464_goc__sad` | 1,318.76 | 455.74 | 15,900.84 | 16,058.13 |
| `30000_goc` | 1,507.95 | 499.81 | 0/5 passed | 34,494.12 |
| `78484_epigrids` | 5,637.51 | 2,553.85 | 104,479.24 | 83,390.69 |

Native OPF's 1.0.0 rerun shared the CPU with another benchmark. The baselines ran in the earlier session. Native OPF targeted `1e-6` and MadNLP targeted `1e-8`. Both external KKT checks passed on all 60 Native OPF runs at `1e-5`.

[Timing and accuracy](#timing-and-accuracy) Â· [Benchmark scripts](benchmarks/) Â· [Third-party notices](THIRD_PARTY_NOTICES.md)

Authorship: the solver, tests, scripts and documentation were written by AI coding agents.

## Solve a MATPOWER case

Put `pglib_opf_case118_ieee.m` from the [pinned PGLib snapshot](https://github.com/power-grid-lib/pglib-opf/tree/dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3) in the working directory. This example solves the published case, then raises active and reactive loads by 1.5%.

```python
from pathlib import Path
from native_opf import Solver, convert

grid, bounds, demand, rows = convert(Path("pglib_opf_case118_ieee.m").read_bytes())
anchor, audit, attempts = Solver(grid, bounds).solve(demand)
if anchor is None:
    raise RuntimeError((audit, attempts))

plan = Solver(grid, bounds, anchor, demand)
point, audit, attempts = plan.solve(demand * 1.015)
if point is None:
    raise RuntimeError((audit, attempts))

print(audit["cost"], audit["kkt"], point.x[:grid.nb])
```

Call `plan.solve(new_demand)` for each load scenario. The solver tries the anchor first when total active demand changes by at most 12% from the anchor load. Keep the grid, bounds and anchor unchanged. Build a new plan if the network changes.

`convert` reads numeric MATPOWER v2 tables without executing MATLAB. It supports convex active generation costs through degree two, fixed taps and phase shifts, and one reference bus. It filters offline devices and returns the original bus IDs and zero-based row indices in `rows`.

### Units and results

| Field | Contents in array order |
|---|---|
| `demand` | Active bus loads, then reactive bus loads, in per unit |
| `point.x` | Voltage magnitudes, bus angles in radians, active generation, reactive generation |
| `point.lam_x` | Bound multipliers in the same order as `point.x` |
| `point.lam_g` | Active and reactive balance multipliers, then thermal multipliers at both ends of rated branches |
| `point.angle` | Signed branch angle multipliers |
| `attempts` | Trials in chronological order, including rejected trials |

Multiply per-unit generator powers by `grid.base_mva` to get MW and MVAr. The reference angle is zero. Branch limits apply to the sending angle minus the receiving angle before the phase shift. Other bus angles have no individual bounds.

`audit["cost"]` reports the unscaled objective. Multipliers use the objective divided by `grid.cost_scale`. When identical parallel circuits share a binding constraint, use the sum of their multipliers. The same ambiguity can arise at the two ends of a lossless line.

## How it works

The solver eliminates generator and limit variables locally, leaving four unknowns per bus. It orders buses by minimum fill and factors the symmetric indefinite system with a supernodal block LDLáµ€ factorization and 4x4 Bunch-Parlett pivots.

A warm attempt gets up to 64 steps. If needed, the solver tries a transformer-based cold start and a recovery pass, each with a 240-step limit. The Python audit reconstructs branch flows and checks each candidate before returning it.

<details>
<summary>Solver diagram and module map</summary>

```mermaid
flowchart TD
    A["MATPOWER tables"] -->|convert| B["Grid, bounds and demand"]
    B -->|order buses| C["Reusable network plan"]
    C -->|initialize| D["Warm or cold start"]
    D -->|solve| E["Interior-point iterations"]
    E -->|check candidate| F["Float64 KKT audit"]
    F -->|pass| G["Point and audit"]
    F -->|retry if available| D
```

| Module | Responsibility |
|---|---|
| [matcase.py](native_opf/matcase.py) | Parse tables and map active devices to source rows |
| [solver.py](native_opf/solver.py) | Manage the Rust handle, starts, retries and candidate selection |
| [start.py](native_opf/start.py) | Construct initial points |
| [solver.rs](native_opf/solver.rs) | Check connectivity, order buses, factor the system and run the interior-point iterations |
| [audit.py](native_opf/audit.py) | Recompute feasibility, stationarity and complementarity |
| [checks.py](native_opf/checks.py) and [test.py](native_opf/test.py) | Test the audit against corrupted points and exercise the solver |
| [build.py](native_opf/build.py) | Compile the shared library directly with rustc |

</details>

## Timing and accuracy

Native OPF wall time includes plan construction, initialization, all attempts and the package audit. It excludes parsing, compilation and external verification. The [original interleaved summary](results/final_5rep_summary.json) underlies the comparison in [RESULTS.md](RESULTS.md). The table above uses the release rerun because its individual timings are available.

On `20758_epigrids`, IPOPT reached a stationary point with a 0.82% higher cost than Native OPF. On `30000_goc`, all five IPOPT runs failed verification. The `78484_epigrids` case has 78,478 active buses.

The audit requires finite metrics, zero angle overrun and maximum KKT residual and constraint violation below `1e-5`. It checks power balance, both branch ends, bounds, stationarity on free coordinates and complementarity. A passing point can be a local solution or a saddle point. If `point` is `None`, no candidate passed the audit. This does not establish infeasibility.

<details>
<summary>Additional benchmark datasets</summary>

| Experiment | Measurements |
|---|---|
| [CPU kernels](results/ablations_v91.csv) | Scalar, AVX2 and AVX-512 timings |
| [GPU comparison](results/flagship_5rep.csv) | MadNLP with cuDSS on an RTX 3070 |
| [Stressed loads](results/panels.csv) | Cold and warm attempts at changed demand |
| [Unseen networks](results/unseen14_v91.csv) | Cross-solver results on held-out grids |
| [Non-PGLib cases](results/holdout_non_pglib.csv) | Input compatibility and solve outcomes |
| [RTE contingencies](results/rte_n1_v91.csv) | Single-branch outages and changes in cost |

</details>

### Reproduce the nominal sweep

Download the pinned PGLib snapshot linked above with original line endings. The [runner](pglib.py) checks each Git blob ID against [the manifest](corpus.json) and writes a new CSV. The sweep uses the package audit. The [external verifiers and baseline scripts](benchmarks/README.md) require separate setup.

```sh
uv run --no-sync python -B pglib.py /path/to/pglib-opf nominal.csv
uv run --no-sync python -B pglib.py /path/to/pglib-opf api30k.csv --case pglib_opf_case30000_goc__api
```

## Build and test

The default build targets the local CPU. Rebuild on each host or set `OPF_TARGET_CPU` before building. On x86-64, use `x86-64-v3` for AVX2 with FMA or `x86-64` for scalar kernels. The Rust library has no Cargo dependencies.

```sh
uv run --no-sync python -B -m native_opf.test
rustc --edition=2021 --test -Copt-level=3 -Ctarget-cpu=native native_opf/solver.rs -o unit
./unit
```

The default thread budget uses up to eight physical cores. The solver may use fewer workers on small problems. Set `OPF_THREADS=1` when distributing cases across processes. With Python multiprocessing, use `spawn` or construct each `Solver` after `fork()` to avoid inheriting a locked handle.

<details>
<summary>Raw C interface requirements</summary>

Keep buffers aligned and large enough for the supplied dimensions. Mutable buffers must not overlap other inputs or outputs. Allocate `steps + 1` entries for `trace` and one row per branch for a non-null `limits` array. Serialize calls on each raw grid handle, including destruction. The Python wrapper uses a per-handle lock.

</details>

## License and provenance

Native OPF is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Commercial use requires a separate license. See [Third-party notices](THIRD_PARTY_NOTICES.md) for the fdlibm trigonometric coefficients and the sparse LDLáµ€ algorithm references.
