# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Initial point from an admittance-weighted fit to taps and phase shifts (pure Rust + NumPy)."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Point:
    x: np.ndarray
    lam_g: np.ndarray
    lam_x: np.ndarray


def flat_start(grid, demand):
    n, m = grid.nb, grid.ng
    lower = grid.pg_min
    cap = grid.pg_max - lower
    p = lower + cap * ((1.02 * demand[:n].sum() - lower.sum()) / cap.sum())
    q = np.clip(np.zeros(m), grid.qg_min, grid.qg_max)
    return Point(
        np.r_[np.ones(n), np.zeros(n), p, q],
        np.r_[np.full(n, -0.3), np.zeros(n + 2 * int(grid.has_rate_mask.sum()))],
        np.zeros(2 * (n + m)),
    )


def _wrap_shift_rad(shift_rad):
    """Wrap phase-shifter angles into (-pi, pi] to avoid 2*pi wrap blowups."""
    s = np.asarray(shift_rad, dtype=np.float64)
    return np.ascontiguousarray(np.pi - ((np.pi - s) % (2.0 * np.pi)), dtype=np.float64)


def _transformer_start(grid, demand):
    from .solver import _library

    point = flat_start(grid, demand)
    # Fit log-voltage and angle differences to transformer ratios and phase shifts
    # via the native Rust sparse SPD LDL^T solver (zero SciPy dependency).
    n, m = int(grid.nb), int(grid.ne)
    f_idx = np.asarray(grid.f_idx)
    t_idx = np.asarray(grid.t_idx)
    gft = np.asarray(grid.Gft, dtype=np.float64)
    bft = np.asarray(grid.Bft, dtype=np.float64)
    tap = np.asarray(grid.tap_ratio, dtype=np.float64)
    sh_raw = np.asarray(grid.shift_rad, dtype=np.float64)
    slack_arr = np.asarray(grid.slack_idx)
    if (
        n <= 0
        or m < 0
        or slack_arr.size != 1
        or f_idx.shape != (m,)
        or t_idx.shape != (m,)
        or gft.shape != (m,)
        or bft.shape != (m,)
        or tap.shape != (m,)
        or sh_raw.shape != (m,)
        or f_idx.dtype.kind not in "iu"
        or t_idx.dtype.kind not in "iu"
        or not (
            np.isfinite(gft).all()
            and np.isfinite(bft).all()
            and np.isfinite(tap).all()
            and (tap > 0.0).all()
            and np.isfinite(sh_raw).all()
        )
    ):
        raise ValueError("Invalid grid or transformer start arrays")
    slack = int(slack_arr.item())
    if slack < 0 or slack >= n or (m > 0 and not (((f_idx >= 0) & (f_idx < n)).all() and ((t_idx >= 0) & (t_idx < n)).all())):
        raise ValueError("Bad bus index in transformer start")
    edges = np.ascontiguousarray(np.column_stack((f_idx, t_idx)), dtype=np.uintp)
    weights = np.ascontiguousarray(gft * gft + bft * bft, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite admittance weights in transformer start")
    log_tap = np.ascontiguousarray(np.log(tap), dtype=np.float64)
    shift = _wrap_shift_rad(sh_raw)
    vm = np.empty(n, dtype=np.float64)
    va = np.empty(n, dtype=np.float64)
    rc = int(
        _library().transformer_start_standalone(
            n, m, edges, weights, log_tap, shift, slack, vm, va
        )
    )
    if rc != 0 or not (np.isfinite(vm).all() and np.isfinite(va).all() and (vm > 0.0).all()):
        return point
    point.x[:n] = vm
    point.x[n : 2 * n] = va
    return point
