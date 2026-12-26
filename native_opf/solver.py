# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Sparse AC OPF with one fixed grid and optional independent warm anchor."""

import ctypes as ct
import weakref
from functools import cache
from threading import Lock
from time import perf_counter

import numpy as np

from .start import Point, _transformer_start, _wrap_shift_rad

from .audit import verify
from .build import BIN, EXT, ROOT, check


@cache
def _library():
    lib = ct.CDLL(str(BIN / f"solver.{EXT}"))
    check(ROOT / "solver.rs", lib)
    ptr, size, number = ct.c_void_p, ct.c_size_t, ct.c_double
    matrix = np.ctypeslib.ndpointer(
        dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    matrix_w = np.ctypeslib.ndpointer(
        dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    ends = np.ctypeslib.ndpointer(
        dtype=np.uintp, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    lib.order.argtypes = [
        size,
        size,
        ends,
        np.ctypeslib.ndpointer(
            dtype=np.uintp, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        ),
    ]
    lib.order.restype = None
    lib.connected_components.argtypes = [size, size, ends]
    lib.connected_components.restype = size
    lib.create.argtypes = [size, size, size, ends, matrix, matrix, matrix]
    lib.create.restype = ptr
    lib.destroy.argtypes = [ptr]
    lib.destroy.restype = None
    vec1 = np.ctypeslib.ndpointer(
        dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    vec1_w = np.ctypeslib.ndpointer(
        dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    lib.transformer_start.argtypes = [ptr, vec1, vec1, size, vec1_w, vec1_w]
    lib.transformer_start.restype = ct.c_int32
    lib.transformer_start_standalone.argtypes = [
        size,
        size,
        ends,
        vec1,
        vec1,
        vec1,
        size,
        vec1_w,
        vec1_w,
    ]
    lib.transformer_start_standalone.restype = ct.c_int32
    lib.solve.argtypes = [
        ptr,
        matrix,
        matrix_w,
        matrix_w,
        matrix_w,
        size,
        number,
        number,
        number,
        vec1_w,
        ptr,
        ct.c_uint8,
    ]
    lib.solve.restype = ct.c_int32
    return lib


class Solver:
    """Do not modify the grid during the lifetime of a solver."""

    def __copy__(self):
        raise TypeError("Solver instances cannot be shallow-copied")

    def __deepcopy__(self, memo):
        raise TypeError("Solver instances cannot be deep-copied")

    def __init__(self, grid, bounds, anchor=None, nominal=None):
        self.grid = grid
        if not (
            grid.cost_scale > 0
            and np.isfinite(grid.cost_scale)
            and grid.nb > 1
            and grid.ne > 0
            and grid.ng > 0
        ):
            raise ValueError("Invalid dimensions or cost scale")
        for lo, hi in [
            (grid.vm_min, grid.vm_max),
            (grid.pg_min, grid.pg_max),
            (grid.qg_min, grid.qg_max),
        ]:
            if not (lo <= hi).all():
                raise ValueError("Inverted box")
            w = hi - lo
            if not ((w == 0) | (w > 1e-9)).all():
                raise ValueError("Near-fixed box")
        if not (grid.vm_min > 0).all() or not (grid.pg_max > grid.pg_min).any():
            raise ValueError(
                "Expected positive voltage and at least one dispatchable unit"
            )
        if not (np.isfinite(grid.c2).all() and (grid.c2 >= 0).all()):
            raise ValueError("Concave or nonfinite quadratic cost")
        if grid.slack_idx.size != 1 or not np.array_equal(
            grid.non_slack_mask, np.arange(grid.nb) != grid.slack_idx.item()
        ):
            raise ValueError("Need one reference")
        for idx in (grid.f_idx, grid.t_idx, grid.gen_bus_idx, grid.slack_idx):
            if not ((idx >= 0) & (idx < grid.nb)).all():
                raise ValueError("Bad bus index")

        self.bounds = np.array(bounds, dtype=float, copy=True)
        if (
            self.bounds.shape != (grid.ne, 2)
            or not np.isfinite(self.bounds).all()
            or not (self.bounds[:, 0] < self.bounds[:, 1]).all()
        ):
            raise ValueError("Expected finite, ordered angle bounds per branch")
        if (anchor is None) != (nominal is None):
            raise ValueError("Supply both anchor and nominal demand")
        n, m, ng = int(grid.nb), int(grid.ne), int(grid.ng)
        self.n = n
        self.rated = grid.has_rate_mask
        # The native initializer reads exactly one tap and shift per branch.
        if (
            grid.tap_ratio.shape != (m,)
            or grid.shift_rad.shape != (m,)
            or not np.isfinite(grid.tap_ratio).all()
            or not (grid.tap_ratio > 0).all()
            or not np.isfinite(grid.shift_rad).all()
        ):
            raise ValueError("Invalid transformer ratios or shifts")
        self.shifted = float(np.abs(_wrap_shift_rad(grid.shift_rad)).max()) > 0.1
        i, j = grid.f_idx, grid.t_idx
        if (i == j).any():
            raise ValueError("self branches cannot be eliminated as two-terminal edges")
        # Rust reads exactly m pairs. Check dimensions before entering the FFI.
        if (
            i.shape != (m,)
            or j.shape != (m,)
            or grid.gen_bus_idx.shape != (ng,)
            or self.rated.shape != (m,)
            or self.rated.dtype != np.bool_
            or any(a.dtype.kind not in "iu" for a in (i, j, grid.gen_bus_idx))
        ):
            raise ValueError("Invalid index or rating arrays")
        edges = np.ascontiguousarray(np.column_stack((i, j)), dtype=np.uintp)
        lib = _library()
        if int(lib.connected_components(n, m, edges)) != 1:
            raise ValueError("Disconnected network (multiple islands)")
        if anchor is not None:
            self.nominal_p = self._demand(nominal)[:n].sum()
            self.anchor = self._validate_point(anchor, require_finite=False)
        else:
            self.anchor = None
        rank = np.empty(n, dtype=np.uintp)
        lib.order(n, m, edges, rank)
        self.order = np.argsort(rank)
        self.rank = rank
        ends = np.ascontiguousarray(np.column_stack((rank[i], rank[j])), dtype=np.uintp)
        # Non-slack bus angles are unbounded per MATPOWER/PowerModels; slack bus is fixed to 0.
        amin = np.where(grid.non_slack_mask, -np.inf, 0.0)
        amax = np.where(grid.non_slack_mask, np.inf, 0.0)
        buses = np.ascontiguousarray(
            np.column_stack((grid.gs_pu, grid.bs_pu, grid.vm_min, grid.vm_max, amin, amax))[
                self.order
            ],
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
                    np.where(self.rated, grid.rate_a_sq, np.inf),
                )
            ),
            dtype=np.float64,
        )
        generators = np.ascontiguousarray(
            np.column_stack(
                (
                    rank[grid.gen_bus_idx],
                    grid.pg_min,
                    grid.pg_max,
                    grid.qg_min,
                    grid.qg_max,
                    grid.c2 / grid.cost_scale,
                    grid.c1 / grid.cost_scale,
                )
            ),
            dtype=np.float64,
        )
        if (
            ends.shape != (m, 2)
            or buses.shape != (n, 6)
            or lines.shape != (m, 9)
            or generators.shape != (ng, 7)
            or self.rated.shape != (m,)
        ):
            raise ValueError("Inconsistent grid dimensions")
        if not (
            np.isfinite(buses[:, :4]).all()
            and not np.isnan(buses[:, 4:]).any()
            and np.isfinite(lines[:, :8]).all()
            and np.isfinite(generators).all()
            and np.isfinite(lines[self.rated, 8]).all()
            and (lines[self.rated, 8] > 0).all()
        ):
            raise ValueError("Invalid grid coefficient")
        self.lib = lib
        self.ptr = self.lib.create(n, m, ng, ends, buses, lines, generators)
        if not self.ptr:
            raise RuntimeError("Native solver creation failed")
        self._lock = Lock()
        self._cached_start_v = None
        weakref.finalize(self, self.lib.destroy, self.ptr)

    def _validate_point(self, pt, require_finite=True):
        n, m, ng = self.n, int(self.grid.ne), int(self.grid.ng)
        nr = int(self.rated.sum())
        if not all(hasattr(pt, k) for k in ("x", "lam_g", "lam_x")):
            raise ValueError("Invalid point object")
        x = np.array(pt.x, dtype=np.float64, copy=True)
        lam_g = np.array(pt.lam_g, dtype=np.float64, copy=True)
        lam_x = np.array(pt.lam_x, dtype=np.float64, copy=True)
        raw_ang = getattr(pt, "angle", None)
        if raw_ang is None:
            ang = np.zeros(m, dtype=np.float64)
        else:
            ang = np.array(raw_ang, dtype=np.float64, copy=True)
        if (
            x.shape != (2 * n + 2 * ng,)
            or lam_g.shape != (2 * n + 2 * nr,)
            or lam_x.shape != (2 * n + 2 * ng,)
            or ang.shape != (m,)
        ):
            raise ValueError("Inconsistent starting point shape")
        if require_finite and not (
            np.isfinite(x).all()
            and np.isfinite(lam_g).all()
            and np.isfinite(lam_x).all()
            and np.isfinite(ang).all()
        ):
            raise ValueError("Nonfinite starting point")
        out = Point(x, lam_g, lam_x)
        out.angle = ang
        return out

    def _fast_transformer_start(self, demand):
        g = self.grid
        n, m = g.nb, g.ng
        if self._cached_start_v is None:
            log_tap = np.ascontiguousarray(np.log(g.tap_ratio), dtype=np.float64)
            shift = _wrap_shift_rad(g.shift_rad)
            vm_r = np.empty(n, dtype=np.float64)
            va_r = np.empty(n, dtype=np.float64)
            slack_r = int(self.rank[g.slack_idx.item()])
            with self._lock:
                rc = int(self.lib.transformer_start(self.ptr, log_tap, shift, slack_r, vm_r, va_r))
            if rc == 0 and np.isfinite(vm_r).all() and np.isfinite(va_r).all() and (vm_r > 0.0).all():
                self._cached_start_v = (vm_r[self.rank], va_r[self.rank])
            else:
                self._cached_start_v = (np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64))
        vm, va = self._cached_start_v
        lower = g.pg_min
        cap = g.pg_max - lower
        p = lower + cap * ((1.02 * demand[:n].sum() - lower.sum()) / cap.sum())
        q = np.clip(np.zeros(m), g.qg_min, g.qg_max)
        return Point(
            np.r_[vm, va, p, q],
            np.r_[np.full(n, -0.3), np.zeros(n + 2 * int(g.has_rate_mask.sum()))],
            np.zeros(2 * (n + m)),
        )

    def _demand(self, d):
        d = np.asarray(d, dtype=float)
        if d.shape != (2 * self.grid.nb,) or not np.isfinite(d).all():
            raise ValueError("Expected finite [Pd,Qd]")
        return d

    def _attempt(
        self,
        demand,
        start,
        push,
        steps,
        damping=1e-6,
        tol=1e-6,
        explicit=True,
        recovery=False,
    ):
        steps = int(steps)
        if steps < 0 or steps > 2**31 - 2:
            raise ValueError("Invalid step budget")
        n, m, ng = self.n, int(self.grid.ne), int(self.grid.ng)
        nr = int(self.rated.sum())
        sx = np.asarray(start.x, dtype=np.float64)
        slx = np.asarray(start.lam_x, dtype=np.float64)
        slg = np.asarray(start.lam_g, dtype=np.float64)
        if sx.shape != (2 * n + 2 * ng,) or slx.shape != (2 * n + 2 * ng,) or slg.shape != (2 * n + 2 * nr,):
            raise ValueError("Inconsistent starting point")
        raw_ang = getattr(start, "angle", None)
        ang_vec = np.zeros(m, dtype=np.float64) if raw_ang is None else np.asarray(raw_ang, dtype=np.float64)
        if ang_vec.shape != (m,):
            raise ValueError("Invalid angle dual")
        if not (
            np.isfinite(sx).all()
            and np.isfinite(slx).all()
            and np.isfinite(slg).all()
            and np.isfinite(ang_vec).all()
        ):
            return None, np.array([float("inf")], dtype=np.float64)
        cuts = [n, 2 * n, 2 * n + ng]
        v, a, p, q = np.split(sx, cuts)
        mv, ma, mp, mq = np.split(slx, cuts)
        lp, lq, mu = np.split(slg, cuts[:2])
        load = np.ascontiguousarray(demand.reshape(2, -1).T[self.order], dtype=np.float64)
        bus = np.ascontiguousarray(np.column_stack((v, a, lp, lq, mv, ma))[self.order], dtype=np.float64)
        gen = np.ascontiguousarray(np.column_stack((p, q, mp, mq)), dtype=np.float64)
        thermal = np.zeros((m, 2), dtype=np.float64)
        thermal[self.rated] = mu.reshape(2, -1).T
        if gen.shape != (ng, 4) or bus.shape != (n, 6) or load.shape != (n, 2):
            raise ValueError("Inconsistent starting point")
        rows = (
            np.ascontiguousarray(np.c_[self.bounds, ang_vec], dtype=np.float64)
            if explicit
            else None
        )
        if explicit and (
            rows.shape != (m, 3)
            or rows.dtype != np.float64
            or not rows.flags.c_contiguous
        ):
            raise ValueError("Invalid angle dual")
        trace = np.full(steps + 1, np.nan, dtype=np.float64)
        with self._lock:
            k = self.lib.solve(
                self.ptr,
                load,
                bus,
                gen,
                thermal,
                steps,
                damping,
                tol,
                push,
                trace,
                rows.ctypes.data if explicit else None,
                1 if recovery else 0,
            )
        if k < 0:
            return None, trace[:-k]
        v, a, lp, lq, mv, ma = bus[self.rank].T
        p, q, mp, mq = gen.T
        result = Point(
            np.r_[v, a, p, q],
            np.r_[lp, lq, *thermal[self.rated].T],
            np.r_[mv, ma, mp, mq],
        )
        result.angle = rows[:, 2].copy() if explicit else np.zeros(m)
        return result, trace[: k + 1]

    def solve(self, demand):
        """Return (audited point or None, winning or last audit, ordered attempts)."""
        d = self._demand(demand)
        path = []

        def starts():
            if self.anchor is not None and abs(
                d[: self.n].sum() - self.nominal_p
            ) <= 0.12 * abs(self.nominal_p):
                yield "warm", self.anchor, 0.2 if self.shifted else 0.01, 64
            start = self._fast_transformer_start(d)
            yield "cold", start, 0.2, 240
            yield "recovery", start, 0.2, 240

        def attempt(method, start, push, steps, force_recovery=False):
            t = perf_counter()
            p, h = self._attempt(
                d,
                start,
                push,
                steps,
                recovery=force_recovery or (method == "recovery"),
            )
            entry = dict(
                method=method,
                push=push,
                it=len(h) - 1,
                last=h[-1],
                solve_ms=1000 * (perf_counter() - t),
                verify_ms=0.0,
                ok=False,
            )
            path.append(entry)
            return p, entry

        for method, start, push, steps in starts():
            p, first = attempt(method, start, push, steps)
            if p is None:
                report = dict(ok=False, error="no point")
                continue
            candidates = [(p, first)]
            # Scale-invariant extreme active balance-price safeguard: reopen the
            # barrier once from a contracted angle profile if max|lam_p| exceeds
            # 1000x the median active balance price (invariant to cost_scale and
            # baseMVA, avoiding single-case angle-dual overfitting).
            lp_abs = np.abs(p.lam_g[: self.n])
            max_lp = float(np.max(lp_abs))
            med_lp = float(np.median(lp_abs))
            high_lam = bool(np.isfinite(max_lp) and max_lp > 1e3 * max(med_lp, 1.0))
            if high_lam:
                seed = Point(p.x.copy(), p.lam_g, p.lam_x)
                seed.angle = p.angle
                seed.x[self.n : 2 * self.n] *= 0.9
                q, other = attempt("recenter", seed, 1.0, 64)
                if q is not None:
                    # Rank using the exact quadratic cost difference. Audit in
                    # that order so only a verified point can displace the first.
                    g = self.grid
                    pg = slice(2 * self.n, 2 * self.n + g.ng)
                    a, b = p.x[pg], q.x[pg]
                    delta = (b - a) @ (g.c1 + g.c2 * (a + b))
                    candidates.append((q, other))
                    if delta < 0:
                        candidates.reverse()

            for i, (candidate, entry) in enumerate(candidates):
                t = perf_counter()
                report = verify(self.grid, candidate, d, self.bounds, candidate.angle)
                entry.update(ok=report["ok"], verify_ms=1000 * (perf_counter() - t))
                if report["ok"]:
                    for _, unused in candidates[i + 1 :]:
                        unused["screened"] = "not preferred by cost, not audited"
                    return candidate, report, path
                entry["rejected"] = report
        return None, report, path
