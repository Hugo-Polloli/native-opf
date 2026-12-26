# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Audit using complex polar edge terms from 2x2 branch admittances, independent of solver derivatives."""

import numpy as np


def verify(g, p, d, bounds, angle=None):
    assert (bounds[:, 0] < bounds[:, 1]).all()
    if angle is None:
        angle = np.zeros(g.ne)
    assert angle.shape == (g.ne,) and bounds.shape == (g.ne, 2)
    if not all(np.isfinite(v).all() for v in (angle, p.x, p.lam_x, p.lam_g, d, bounds)):
        return dict(ok=False, error="nonfinite")
    n = g.nb
    m = g.ng
    vm, va, pg, qg = np.split(p.x, [n, 2 * n, 2 * n + m])
    if (vm <= 0).any():
        return dict(ok=False, error="nonpositive voltage")
    lp, lq, mu = np.split(p.lam_g, [n, 2 * n])
    rated = np.tile(g.has_rate_mask, 2)
    f, t = g.f_idx, g.t_idx
    i, j = np.r_[f, t], np.r_[t, f]
    # Supports general asymmetric 2x2 branch admittances (Gff..Btt), including
    # PowSyBl/PowerModels asymmetric shunts and transformer core losses.
    b = np.r_[g.Gff - 1j * g.Bff, g.Gtt - 1j * g.Btt] * vm[i] ** 2
    c = (
        np.r_[g.Gft - 1j * g.Bft, g.Gtf - 1j * g.Btf]
        * vm[i]
        * vm[j]
        * np.exp(1j * (va[i] - va[j]))
    )
    S = b + c
    sh = (g.gs_pu - 1j * g.bs_pu) * vm**2

    def sums(b, w):
        return np.bincount(b, w, minlength=n)

    gen = g.gen_bus_idx
    P = sums(gen, pg) - d[:n] - sums(i, S.real) - sh.real
    Q = sums(gen, qg) - d[n:] - sums(i, S.imag) - sh.imag
    slack = int(g.slack_idx.item())
    pf = max(np.max(abs(P)), np.max(abs(Q)), abs(va[slack]))
    w = -lp[i] + 1j * lq[i]
    w[rated] += 2 * mu * S[rated].conj()
    dv = (
        sums(i, (w * (2 * b + c)).real)
        + sums(j, (w * c).real)
        - 2 * (lp * sh.real + lq * sh.imag)
    ) / vm
    va_grad = sums(i, -(w * c).imag) + sums(j, (w * c).imag)
    va_grad += sums(f, angle) - sums(t, angle)
    grad = np.r_[
        dv,
        va_grad,
        (2 * g.c2 * pg + g.c1) / g.cost_scale + lp[gen],
        lq[gen],
    ]
    amin = np.where(g.non_slack_mask, -np.inf, 0.0)
    amax = np.where(g.non_slack_mask, np.inf, 0.0)
    lo = np.r_[g.vm_min, amin, g.pg_min, g.qg_min]
    hi = np.r_[g.vm_max, amax, g.pg_max, g.qg_max]
    z = p.lam_x
    free = (hi - lo) > 1e-9
    stat_vec = abs(grad + z)
    stat = float(np.max(stat_vec[free], initial=0.0))
    stat_fixed = float(np.max(stat_vec[~free], initial=0.0))

    def fb(u, v):
        # Cancellation-free Fischer-Burmeister NCP residual |u + v - hypot(u, v)|.
        if u.size == 0:
            return 0.0
        au, av = np.abs(u), np.abs(v)
        big = np.maximum(au, av)
        small = np.minimum(au, av)
        corr = small * (small / np.where(big == 0.0, 1.0, np.hypot(u, v) + big))
        rem = np.where(
            au >= av,
            v + 2.0 * np.minimum(u, 0.0),
            u + 2.0 * np.minimum(v, 0.0),
        )
        return float(np.max(np.abs(rem - corr), initial=0.0))

    def err(a):
        return float(np.max(a, initial=0.0))

    gap = hi - p.x
    low = p.x - lo
    rate = np.tile(g.rate_a, 2)[rated]
    free_hi = free & np.isfinite(hi)
    free_lo = free & np.isfinite(lo)
    free_unb_hi = free & ~np.isfinite(hi)
    free_unb_lo = free & ~np.isfinite(lo)
    fbbox = max(
        fb(gap[free_hi], np.maximum(0.0, z[free_hi])),
        fb(low[free_lo], np.maximum(0.0, -z[free_lo])),
        err(z[free_unb_hi]),
        err(-z[free_unb_lo]),
    )
    fbt = fb(rate**2 - abs(S[rated]) ** 2, mu)
    diff = va[f] - va[t]
    margin_lo = diff - bounds[:, 0]
    margin_hi = bounds[:, 1] - diff
    angle_violation = max(err(-margin_lo), err(-margin_hi))
    fba = max(fb(margin_lo, np.maximum(-angle, 0.0)), fb(margin_hi, np.maximum(angle, 0.0)))
    kkt = max(stat, pf, fbbox, fbt, fba, err(abs(low[~free])), err(-mu))
    violation = max(angle_violation, err(-low), err(-gap), err(abs(S[rated]) - rate))
    cost = float((g.c2 * pg**2 + g.c1 * pg + g.c0).sum())
    return dict(
        ok=bool(
            np.isfinite([stat, pf, fbbox, fbt, fba, kkt, violation, cost]).all()
            and angle_violation == 0.0
            and max(kkt, violation) < 1e-5
        ),
        priced_box_overrun=g.cost_scale
        * float(abs(z) @ np.maximum(0.0, np.maximum(-low, -gap))),
        pf=pf,
        angle_violation=angle_violation,
        fb_angle=fba,
        angle_price=err(abs(angle)),
        priced=int((abs(angle) > 1e-5).sum()),
        ineq=max(
            angle_violation,
            err(np.delete(-low, n + slack)),
            err(np.delete(-gap, n + slack)),
            err(abs(S[rated]) - rate),
        ),
        kkt=kkt,
        cost=cost,
        max_angle=float(abs(va[f] - va[t]).max()),
        stationarity=stat,
        stationarity_fixed=stat_fixed,
        fb_box=fbbox,
        fb_line=fbt,
        slack=float(max(abs(P[slack]), abs(Q[slack]))),
        dual_negative=err(-mu),
    )
