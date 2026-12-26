# Third-Party Notices and Independent Algorithm Attributions (`native-opf`)

This document records (1) required third-party notices for code or numerical
constants redistributed in `native-opf`, (2) runtime dependency licenses, and
(3) academic algorithm attributions documenting independent implementation (no source copied).

## 1. Required Third-Party Notice: Sun Microsystems `fdlibm` (1993)

The range-reduction constants (`PIO2_1`, `PIO2_2`, `PIO2_3`) and degree-11/12
minimax polynomial coefficients (`S1..S6`, `C1..C6`) used in `sincos_batch8`
(`native_opf/solver.rs`) are derived from Sun Microsystems `fdlibm`
(`e_rem_pio2.c`, `k_sin.c`, `k_cos.c`):

```text
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
Developed at SunSoft, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this software is freely
granted, provided that this notice is preserved.
```

## 2. Runtime Dependencies (Not Bundled)

`native-opf` compiles to a standalone Rust shared library (`cdylib`) using only
the Rust standard library (`std`, dual-licensed MIT / Apache-2.0) and requires
only NumPy in its Python wrapper. It has zero runtime or build dependencies on
SciPy, Coin-HSL (`MA27`/`MA57`/`MA86`/`MA97`), MUMPS, SuiteSparse, METIS,
Intel MKL, Panua Pardiso, Fortran runtimes, or CUDA.

| Package | Role | License | Bundled? |
|---|---|---|---|
| Rust standard library (`std`) | Core solver compilation | MIT OR Apache-2.0 | Standard toolchain |
| NumPy | Python array interface (`native_opf/*.py`) | BSD-3-Clause | No (user-installed) |
| PGLib-OPF v23.07 | External benchmark suite (referenced by SHA-1 in `corpus.json` only) | CC-BY-4.0 | No (zero `.m` files bundled) |

Optional ecosystem adapters in `adapters/` interface with user-installed
`pandapower` (BSD-3-Clause), `pypowsybl` (MPL-2.0), or `PowerModels.jl`
(BSD-3-Clause) without bundling or copying code from those libraries.

## 3. Independent Academic Algorithm Citations

All sparse linear algebra, ordering, interior-point, and MATPOWER parsing
routines in `native-opf` are independently implemented (no source copied) in Rust and
Python. No source code was copied from SuiteSparse (`LDL`, `AMD`, `CHOLMOD`),
HSL (`MA27`/`MA57`), LAPACK, METIS, MUMPS, IPOPT, MadNLP, MATPOWER, or Clarabel.
The algorithms implemented draw on the following published mathematical literature:

1. **Scalar Sparse SPD `LDL^T` (`transformer_start_standalone`):**
   - T. A. Davis (2005), "Algorithm 849: A Concise Sparse Cholesky Factorization
     Package," *ACM Transactions on Mathematical Software*, 31(4):587-591.
   - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM, Ch. 4.
   - *Implementation note:* Implemented independently from the textbook row-by-row
     elimination-tree reachability algorithm using Rust `Vec` upper lists and a
     simultaneous 2-RHS solve; not derived from LGPL `SuiteSparse/LDL` (`ldl.c`).

2. **Predictor-Corrector Interior-Point Method:**
   - S. Mehrotra (1992), "On the Implementation of a Primal-Dual Interior Point
     Method," *SIAM Journal on Optimization*, 2(4):575-601.

3. **Multiple Centrality Corrections:**
   - J. Gondzio (1996), "Multiple Centrality Corrections in a Primal-Dual Method
     for Linear Programming," *Computational Optimization and Applications*,
     6(2):137-156.

4. **Symmetric Indefinite Pivoting (4x4 Block KKT Pivots):**
   - J. R. Bunch and B. N. Parlett (1971), "Direct Methods for Solving Symmetric
     Indefinite Systems of Linear Equations," *SIAM Journal on Numerical
     Analysis*, 8(4):639-655.
   - J. R. Bunch and L. Kaufman (1977), "Some Stable Methods for Calculating
     Inertia and Solving Symmetric Linear Systems," *Mathematics of
     Computation*, 31(137):163-179.

5. **Elimination Trees, Minimum-Fill Ordering, and Supernodal Factorization:**
   - J. W. H. Liu (1990), "The Role of Elimination Trees in Sparse
     Factorization," *SIAM Journal on Matrix Analysis and Applications*,
     11(1):134-172.
   - E. G. Ng and B. W. Peyton (1993), "Block Sparse Cholesky Algorithms on
     Advanced Uniprocessor Computers," *SIAM Journal on Scientific Computing*,
     14(5):1034-1056.

6. **MATPOWER v2 Input Format and Polar AC-OPF Formulation:**
   - R. D. Zimmerman, C. E. Murillo-Sanchez, and R. J. Thomas (2011),
     "MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power
     Systems Research and Education," *IEEE Transactions on Power Systems*,
     26(1):12-19.
   - H. Wang, C. E. Murillo-Sanchez, R. D. Zimmerman, and R. J. Thomas (2007),
     "On Computational Issues of Market-Based Optimal Power Flow," *IEEE
     Transactions on Power Systems*, 22(3):1185-1193.

7. **Independent KKT Complementarity Verification (Fischer-Burmeister NCP):**
   - A. Fischer (1992), "A Special Newton-Type Optimization Method,"
     *Optimization*, 24(3-4):269-284.
