# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Deliberately corrupt primal and dual data. Every corruption must be caught."""

import copy

import numpy as np

from .audit import verify


def negative(g, b, p, d):
    bad = {}
    for test in (
        "slack",
        "gen",
        "thermal_to",
        "ref",
        "nan",
        "line_limit",
        "stationarity",
        "box",
        "angle_missing",
        "angle_reversed",
        "angle_inactive",
    ):
        q = copy.deepcopy(p)
        l = d.copy()
        bounds = b.copy()
        y = getattr(q, "angle", np.zeros(g.ne))
        if test == "slack":
            l[g.slack_idx.item()] += 0.01
        if test == "gen":
            q.x[2 * g.nb] = float(g.pg_max[0]) + 0.01
        if test == "thermal_to":
            q.lam_g[-1] = -0.01
        if test == "ref":
            q.x[g.nb : 2 * g.nb] += 0.1
        if test == "nan":
            q.lam_x[0] = np.nan
        if test == "line_limit":
            bounds[0] = [1.0, 2.0]
        if test == "stationarity":
            q.lam_g[0] += 0.01
        if test == "box":
            q.lam_x[g.nb + np.flatnonzero(g.non_slack_mask)[0]] += 1.0
        if test in ["angle_missing", "angle_reversed"] and max(abs(y)) < 1e-4:
            continue
        if test == "angle_missing":
            y *= 0
        if test == "angle_reversed":
            y *= -1
        if test == "angle_inactive":
            y[np.argmin(abs(y))] += 0.1
        a = verify(g, q, l, bounds, y)
        assert not a["ok"], test
        bad[test] = a
    return bad
