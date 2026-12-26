# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Literal MATPOWER v2 PGLib input. No MATLAB execution or inferred data."""

import re
from types import SimpleNamespace
import numpy as np


def require(test, why):
    if not test:
        raise ValueError(why)


def parse(raw):
    s = re.sub(r"%[^\r\n]*", "", raw.decode("utf-8-sig", errors="surrogateescape"))
    s = re.sub(r"\.\.\.[ \t]*\r?\n", " ", s).strip()
    head = re.match(r"function\s+mpc\s*=\s*(\w+)\s*(?:\(\s*\))?\s*;?", s)
    require(head, "missing mpc header")
    i = head.end()
    out = {}
    while s[i:].strip() not in ("", "end", "end;"):
        match = re.compile(r"\s*mpc\.(\w+)\s*=\s*(\[[^\]]*\]|[^;]+)\s*;").match(s, i)
        require(match, "unsupported syntax near " + s[i : i + 50])
        key, val = match.groups()
        require(key not in out, "duplicate " + key)
        if val.startswith("["):
            rows = []
            for row in re.split(r"[;\n]", val[1:-1]):
                if row.strip():
                    require(
                        re.fullmatch(r"[\s0-9eE+.,\-]+", row)
                        and not re.search(r"^\s*,|,\s*,|,\s*$", row),
                        "invalid " + key,
                    )
                    rows.append([float(x) for x in row.replace(",", " ").split()])
            out[key] = np.asarray(rows, dtype=float)
            require(out[key].ndim == 2 and np.isfinite(out[key]).all(), key)
        else:
            out[key] = val.strip()
        i = match.end()
    if "areas" in out:
        areas = out.pop("areas")
        require(
            areas.ndim == 2
            and areas.shape[1] == 2
            and np.isfinite(areas).all()
            and np.equal(areas, np.floor(areas)).all()
            and np.isin(areas[:, 1], out["bus"][:, 0]).all(),
            "area metadata",
        )
    require(
        set(out) == {"version", "baseMVA", "bus", "gen", "branch", "gencost"}
        and out["version"] == "'2'",
        "unsupported MATPOWER fields",
    )
    return out


def convert(raw):
    """Read literal PGLib MATPOWER bytes. Return grid, angle bounds, demand and source mapping."""
    r = parse(raw)
    base = float(r["baseMVA"])
    b, u, l, c = (r[k] for k in ("bus", "gen", "branch", "gencost"))
    require(
        0 < base < np.inf and b.shape[1] == l.shape[1] == 13 and u.shape[1] in (10, 21),
        "table widths or baseMVA",
    )
    require(u.shape[1] == 10 or not u[:, 10:16].any(), "generator capability curves")
    require(
        len(c) == len(u) and 5 <= c.shape[1] <= 7 and (c[:, 0] == 2).all(),
        "only P polynomial costs",
    )
    require(
        np.isin(u[:, 7], [0, 1]).all() and np.isin(l[:, 10], [0, 1]).all(), "status"
    )
    require(
        np.isin(b[:, 1], [1, 2, 3, 4]).all() and (b[:, 1] == 3).sum() == 1,
        "one reference bus required",
    )
    require(
        (b[:, 0] > 0).all()
        and (b[:, 0] <= 2**53).all()
        and (b[:, 0] == np.floor(b[:, 0])).all()
        and len(np.unique(b[:, 0])) == len(b),
        "bad bus id",
    )
    ids = set(b[:, 0])
    require(all(set(col) <= ids for col in (l[:, 0], l[:, 1], u[:, 0])), "missing bus")
    bi, ui, li = [
        np.flatnonzero(mask) for mask in (b[:, 1] != 4, u[:, 7] == 1, l[:, 10] == 1)
    ]
    b, u, l, c = b[bi], u[ui], l[li], c[ui]
    n, m, k = len(b), len(u), len(l)
    require(n > 1 and m and k, "empty")
    idx = {v: i for i, v in enumerate(b[:, 0])}

    def indices(col):
        require(set(col) <= idx.keys(), "in-service device on isolated bus")
        return np.array([idx[x] for x in col], np.int64)

    f, t, gb = map(indices, (l[:, 0], l[:, 1], u[:, 0]))
    from .solver import _library

    edges = np.ascontiguousarray(np.column_stack((f, t)), dtype=np.uintp)
    require(
        (f != t).all() and int(_library().connected_components(n, k, edges)) == 1,
        "self loop or island",
    )
    p = np.zeros((m, 3))
    for j, row in enumerate(c):
        q = int(row[3])
        require(
            1 <= q <= 3
            and q == row[3]
            and 4 + q <= len(row)
            and not row[4 + q :].any(),
            "cost degree or padding",
        )
        p[j, -q:] = row[4 : 4 + q]
    p *= np.array([base**2, base, 1])
    require((p[:, 0] >= 0).all(), "concave quadratic cost")
    require(
        (b[:, 11] >= b[:, 12]).all()
        and (b[:, 12] > 0).all()
        and (u[:, 8] >= u[:, 9]).all()
        and (u[:, 3] >= u[:, 4]).all(),
        "box",
    )
    for w in (
        (u[:, 8] - u[:, 9]) / base,
        (u[:, 3] - u[:, 4]) / base,
        b[:, 11] - b[:, 12],
    ):
        require(((w == 0) | (w > 1e-9)).all(), "near-fixed box")
    free_pg = u[:, 8] > u[:, 9]
    require(
        free_pg.any() and np.any(p[free_pg, :2]),
        "degenerate objective or dispatch",
    )
    require(
        (l[:, 5] >= 0).all()
        and (l[:, 8] >= 0).all()
        and np.all(np.hypot(l[:, 2], l[:, 3]) > 0),
        "line",
    )
    rate = l[:, 5] / base
    tap = np.where(l[:, 8] == 0, 1.0, l[:, 8])
    shift = np.deg2rad(l[:, 9])
    z = l[:, 2] + 1j * l[:, 3]
    y = 1 / z
    tr = tap * np.exp(1j * shift)
    diag = y + 0.5j * l[:, 4]
    bounds = np.deg2rad(l[:, 11:13])
    bounds[(l[:, 11:13] == 0).all(1)] = [-2 * np.pi, 2 * np.pi]
    require((bounds[:, 0] < bounds[:, 1]).all(), "inverted or fixed angle")
    cols = dict(
        slack_idx=np.flatnonzero(b[:, 1] == 3),
        non_slack_mask=b[:, 1] != 3,
        gen_bus_idx=gb,
        f_idx=f,
        t_idx=t,
        r_pu=l[:, 2],
        x_pu=l[:, 3],
        b_pu=l[:, 4],
        tap_ratio=tap,
        shift_rad=shift,
        rate_a=rate,
        rate_a_sq=rate**2,
        has_rate_mask=rate > 0,
        gs_pu=b[:, 4] / base,
        bs_pu=b[:, 5] / base,
        vm_min=b[:, 12],
        vm_max=b[:, 11],
        pg_min=u[:, 9] / base,
        pg_max=u[:, 8] / base,
        qg_min=u[:, 4] / base,
        qg_max=u[:, 3] / base,
        free_pg_mask=u[:, 8] > u[:, 9],
        free_qg_mask=u[:, 3] > u[:, 4],
        c2=p[:, 0],
        c1=p[:, 1],
        c0=p[:, 2],
    )
    for key, v in dict(
        ff=diag / tap**2, ft=-y / tr.conj(), tf=-y / tr, tt=diag
    ).items():
        cols["G" + key], cols["B" + key] = v.real, v.imag
    require(all(np.isfinite(v).all() for v in cols.values()), "nonfinite grid")
    g = SimpleNamespace(
        nb=n,
        ng=m,
        ne=k,
        base_mva=base,
        cost_scale=max(float(abs(p[free_pg, :2]).max()), 1.0),
        **{key: a.copy() for key, a in cols.items()},
    )
    d = np.r_[b[:, 2], b[:, 3]] / base
    meta = dict(
        bus_rows=bi,
        gen_rows=ui,
        branch_rows=li,
        bus_ids=b[:, 0].astype(int),
        bounds=bounds,
        base_mva=base,
        cost_scale=g.cost_scale,
        base_demand=d,
        **cols,
    )
    parity(r, g, meta)
    return g, bounds, d, meta


def parity(raw, g, h):
    """Round trip all active OPF fields and test both ends with transformer-side currents."""
    base = g.base_mva
    b, u, l, c = (
        raw[key][h[rows]]
        for key, rows in [
            ("bus", "bus_rows"),
            ("gen", "gen_rows"),
            ("branch", "branch_rows"),
            ("gencost", "gen_rows"),
        ]
    )
    bus = h["bus_ids"]
    n = g.nb

    def same(a, b):
        np.testing.assert_allclose(a, b, rtol=3e-13, atol=2e-12)

    same(
        np.c_[
            bus,
            g.non_slack_mask,
            h["base_demand"].reshape(2, n).T * base,
            g.gs_pu * base,
            g.bs_pu * base,
            g.vm_max,
            g.vm_min,
        ],
        np.c_[b[:, 0], b[:, 1] != 3, b[:, 2:6], b[:, 11:13]],
    )
    same(bus[g.slack_idx], b[b[:, 1] == 3, 0])
    same(
        np.c_[
            bus[g.gen_bus_idx],
            g.qg_max * base,
            g.qg_min * base,
            g.pg_max * base,
            g.pg_min * base,
        ],
        u[:, [0, 3, 4, 8, 9]],
    )
    for mw in (-13.0, 0.0, 47.0):
        same(
            (g.c2 * (mw / base) + g.c1) * (mw / base) + g.c0,
            [np.polyval(row[4 : 4 + int(row[3])], mw) for row in c],
        )
    f, t = g.f_idx, g.t_idx
    same(
        np.c_[
            bus[f],
            bus[t],
            g.r_pu,
            g.x_pu,
            g.b_pu,
            g.rate_a * base,
            g.tap_ratio,
            np.rad2deg(g.shift_rad),
        ],
        np.c_[l[:, :6], np.where(l[:, 8], l[:, 8], 1.0), l[:, 9]],
    )
    same(g.has_rate_mask, l[:, 5] > 0)
    same(g.rate_a_sq, (l[:, 5] / base) ** 2)
    a = l[:, 11:13].copy()
    a[(a == 0).all(1)] = [-360, 360]
    same(np.rad2deg(h["bounds"]), a)
    v = (1 + 0.03 * np.cos(np.arange(n))) * np.exp(0.17j * np.sin(np.arange(n)))
    tr = np.where(l[:, 8], l[:, 8], 1.0) * np.exp(1j * np.pi * l[:, 9] / 180)
    vf, vt = v[f] / tr, v[t]
    current = (vf - vt) / (l[:, 2] + 1j * l[:, 3])

    def Y(key):
        return getattr(g, "G" + key) + 1j * getattr(g, "B" + key)

    for lhs, rhs in [
        (Y("ff") * v[f] + Y("ft") * vt, (current + 0.5j * l[:, 4] * vf) / tr.conj()),
        (Y("tf") * v[f] + Y("tt") * vt, -current + 0.5j * l[:, 4] * vt),
    ]:
        require(
            np.all(abs(lhs - rhs) < 3e-12 * (1 + abs(Y("tt")) + abs(Y("ff")))),
            "phase or charging",
        )
