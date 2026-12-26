"""Independent float64 certificate checker for the pinned PGLib release panel."""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parents[2] / "runs/native/release/inputs.json"
PINS = {Path(r["path"]).name: r for r in json.loads(MANIFEST.read_bytes())["files"]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    path = Path(path)
    data = path.read_bytes()
    pin = PINS[path.name]
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    require(pin["size"] == len(data) and pin["sha"] == blob, "source pin")
    lines = [s.partition("%")[0].strip() for s in data.decode("latin1").splitlines()]
    it = iter(filter(None, lines))
    require(next(it) == "function mpc = " + path.stem, "function identity")
    require(next(it) == "mpc.version = '2';", "MATPOWER version")
    base = float(re.fullmatch(r"mpc\.baseMVA = ([\d.]+);", next(it))[1])
    require(np.isfinite(base) and base > 0, "base")
    tables = {}
    for header in it:
        key = re.fullmatch(r"mpc\.(bus|gen|branch|gencost) = \[", header)[1]
        require(key not in tables, "duplicate table")
        rows = []
        while (line := next(it)) != "];":
            require(line.endswith(";"), "row delimiter")
            rows.append([float(word) for word in line[:-1].split()])
        tables[key] = np.asarray(rows, dtype=np.float64)
        require(np.isfinite(tables[key]).all(), "nonfinite source")
    b, g, e, c = (tables[k] for k in ("bus", "gen", "branch", "gencost"))
    require(
        b.shape[1] == e.shape[1] == 13 and g.shape[1] in (10, 21) and not g[:, 10:20].any(),
        "unexpected schema or capability curves",
    )
    require(
        c.shape == (len(g), 7) and (c[:, 0] == 2).all() and (c[:, 3] == 3).all(),
        "need one quadratic or lower polynomial per generator",
    )
    require(
        np.isin(b[:, 1], [1, 2, 3]).all()
        and np.isin(g[:, 7], [0, 1]).all()
        and np.isin(e[:, 10], [0, 1]).all(),
        "status",
    )
    gr, er = np.flatnonzero(g[:, 7]), np.flatnonzero(e[:, 10])
    offline_constant = c[g[:, 7] == 0, 6].sum()
    g, e, c = g[gr], e[er], c[gr, 4:]
    ids = {int(v): i for i, v in enumerate(b[:, 0])}
    n = len(b)
    require(len(ids) == n and np.array_equal(list(ids), b[:, 0]), "bus IDs")
    (ref,) = np.flatnonzero(b[:, 1] == 3)
    f, t, gen = (np.array([ids[v] for v in col]) for col in (e[:, 0], e[:, 1], g[:, 0]))
    require(
        (f != t).all()
        and (e[:, 5] > 0).all()
        and (e[:, 8] >= 0).all()
        and (e[:, 11] < e[:, 12]).all()
        and (abs(e[:, 11:13]) < 360).all(),
        "unsupported branch",
    )
    graph = [set() for _ in b]
    for i, j in zip(f, t):
        graph[i].add(j)
        graph[j].add(i)
    seen, todo = {ref}, [ref]
    while todo:
        new = graph[todo.pop()] - seen
        seen.update(new)
        todo.extend(new)
    require(len(seen) == n, "island")
    va = np.full(n, np.pi)
    va[ref] = 0
    lo = np.r_[b[:, 12], -va, g[:, 9] / base, g[:, 4] / base]
    hi = np.r_[b[:, 11], va, g[:, 8] / base, g[:, 3] / base]
    require(
        (b[:, 12] > 0).all() and (hi >= lo).all() and not ((hi > lo) & (hi - lo <= 1e-9)).any(),
        "ambiguous box",
    )
    z = e[:, 2] + 1j * e[:, 3]
    require((z != 0).all(), "zero impedance")
    ratio = np.where(e[:, 8] == 0, 1.0, e[:, 8])
    shift = np.deg2rad(e[:, 9])
    return SimpleNamespace(
        name=path.stem,
        base=base,
        b=b,
        g=g,
        e=e,
        c=c,
        gr=gr,
        er=er,
        offline_constant=offline_constant,
        n=n,
        m=len(g),
        k=len(e),
        ref=ref,
        f=f,
        t=t,
        gen=gen,
        lo=lo,
        hi=hi,
        ratio=ratio,
        shift=shift,
        tap=ratio * np.exp(1j * shift),
        z=z,
        charge=0.5j * e[:, 4],
        sh=(b[:, 4] + 1j * b[:, 5]) / base,
        rate=e[:, 5] / base,
        bounds=np.deg2rad(e[:, 11:13]),
    )


def loads(a, scale):
    require(scale in (0.98, 1.0, 1.015, 1.03), "unexpected load scale")
    return a.b[:, 2:4].T.ravel() / a.base * scale


def same(key, actual, expected, exact=False):
    x, y = np.asarray(actual), np.asarray(expected)
    require(
        x.shape == y.shape
        and x.dtype.kind in "biuf"
        and np.isfinite(x).all()
        and (np.array_equal(x, y) if exact else np.allclose(x, y, rtol=2e-14, atol=1e-15)),
        "source mismatch: " + key,
    )


def check_inputs(a, grid, bounds, demand, scale):
    """Raises ValueError on divergence. Feed the actual pre-solve grid and query arrays."""
    same("demand", demand, loads(a, scale))
    same("bounds", bounds, a.bounds, exact=True)
    for key, value in {
        "nb": a.n,
        "ng": a.m,
        "ne": a.k,
        "f_idx": a.f,
        "t_idx": a.t,
        "gen_bus_idx": a.gen,
        "non_slack_mask": np.arange(a.n) != a.ref,
        "has_rate_mask": np.ones(a.k, bool),
    }.items():
        same(key, getattr(grid, key), value, exact=True)
    same("slack_idx", np.asarray(grid.slack_idx).reshape(-1), [a.ref], exact=True)
    y = 1 / a.z
    w = y + a.charge
    for end, adm in {
        "ff": w / a.ratio**2,
        "tt": w,
        "ft": -y / a.tap.conj(),
        "tf": -y / a.tap,
    }.items():
        same("G" + end, getattr(grid, "G" + end), adm.real)
        same("B" + end, getattr(grid, "B" + end), adm.imag)
    for key, value in {
        "gs_pu": a.sh.real,
        "bs_pu": a.sh.imag,
        "vm_min": a.b[:, 12],
        "vm_max": a.b[:, 11],
        "pg_min": a.g[:, 9] / a.base,
        "pg_max": a.g[:, 8] / a.base,
        "qg_min": a.g[:, 4] / a.base,
        "qg_max": a.g[:, 3] / a.base,
        "c2": a.c[:, 0] * a.base**2,
        "c1": a.c[:, 1] * a.base,
        "c0": a.c[:, 2],
        "r_pu": a.z.real,
        "x_pu": a.z.imag,
        "b_pu": a.e[:, 4],
        "tap_ratio": a.ratio,
        "shift_rad": a.shift,
        "rate_a": a.rate,
        "rate_a_sq": a.rate**2,
    }.items():
        same(key, getattr(grid, key), value)


def _terms(a, x, lam, angle, scale, cs):
    # Work behind the ideal transformer. Pull back complex current sensitivities
    # using the real inner product Re(conj(h) * delta), then convert to polar.
    v, theta, p, q = np.split(x, [a.n, 2 * a.n, 2 * a.n + a.m])
    lp, lq, mf, mt = np.split(lam, [a.n, 2 * a.n, 2 * a.n + a.k])
    unit = np.exp(1j * theta)
    voltage = v * unit
    u, w = voltage[a.f] / a.tap, voltage[a.t]
    series = (u - w) / a.z
    i, j = series + u * a.charge, -series + w * a.charge
    sf, st = u * i.conj(), w * j.conj()
    pd, qd = loads(a, scale).reshape(2, -1)
    mismatch = -pd - 1j * qd - a.sh.conj() * v**2
    np.add.at(mismatch, a.gen, p + 1j * q)
    np.subtract.at(mismatch, a.f, sf)
    np.subtract.at(mismatch, a.t, st)
    price = lp + 1j * lq
    hf, ht = 2 * mf * sf - price[a.f], 2 * mt * st - price[a.t]
    di, dj = hf.conj() * u, ht.conj() * w
    ds = (di - dj) / a.z.conj()
    dv = np.zeros(a.n, dtype=complex)
    np.add.at(dv, a.f, (hf * i + di * a.charge.conj() + ds) / a.tap.conj())
    np.add.at(dv, a.t, ht * j + dj * a.charge.conj() - ds)
    radial = (unit.conj() * dv).real - 2 * v * (price * a.sh).real
    angular = (voltage.conj() * dv).imag
    np.add.at(angular, a.f, angle)
    np.subtract.at(angular, a.t, angle)
    mw = p * a.base
    quadratic, linear, constant = a.c.T
    cost = ((quadratic * mw + linear) * mw + constant).sum()
    grad = np.r_[
        radial, angular, (2 * quadratic * mw + linear) * a.base / cs + lp[a.gen], lq[a.gen]
    ]
    return cost, mismatch, np.r_[sf, st], theta[a.f] - theta[a.t], grad


def _max(x):
    return float(np.max(x, initial=0.0))


def _fb(s, y):
    # Stable even when one positive argument dwarfs the other.
    big = np.maximum(abs(s), abs(y))
    small = np.minimum(abs(s), abs(y))
    correction = small * (small / np.where(big == 0, 1.0, np.hypot(s, y) + big))
    remainder = np.where(abs(s) >= abs(y), y + 2 * np.minimum(s, 0.0), s + 2 * np.minimum(y, 0.0))
    return _max(abs(remainder - correction))


def _pair(low, high, signed):
    return max(_fb(low, np.maximum(-signed, 0.0)), _fb(high, np.maximum(signed, 0.0)))


def verify(case, scale, x, lam_g, lam_x, angle, cost_scale, *, demand=None, cost=None):
    """Report source residuals. Malformed or nonfinite certificates fail closed."""
    a = case
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):

            def vec(name, raw, size):
                r = np.asarray(raw)
                require(r.shape == (size,) and r.dtype == np.float64 and np.isfinite(r).all(), name)
                return r

            x = vec("x", x, len(a.lo))
            z = vec("lam_x", lam_x, len(x))
            lam = vec("lam_g", lam_g, 2 * (a.n + a.k))
            angle = vec("angle", angle, a.k)
            require((x[: a.n] > 0).all(), "nonpositive Vm")
            require(
                np.isscalar(cost_scale) and np.isfinite(cost_scale) and cost_scale > 0, "cost_scale"
            )
            if demand is not None:
                same("demand", demand, loads(a, scale))
            obj, bal, flow, diff, grad = _terms(a, x, lam, angle, scale, float(cost_scale))
            if cost is not None:
                same("reported objective", cost, obj)
            free = a.hi > a.lo
            slack = a.n + a.ref
            low, high = x - a.lo, a.hi - x
            l, h = diff - a.bounds[:, 0], a.bounds[:, 1] - diff
            mu, rate = lam[2 * a.n :], np.tile(a.rate, 2)
            pf = max(_max(abs(bal.real)), _max(abs(bal.imag)), abs(float(x[slack])))
            box = np.maximum(0.0, np.maximum(-low, -high))
            stat = _max(abs((grad + z)[free]))
            fixed = _max(abs(low[~free]))
            fb_box = _pair(low[free], high[free], z[free])
            fb_line = _fb(rate**2 - abs(flow) ** 2, mu)
            fb_angle = _pair(l, h, angle)
            angle_err = max(_max(-l), _max(-h))
            negative = _max(-mu)
            kkt = max(pf, stat, fixed, fb_box, fb_line, fb_angle, negative)
            thermal = abs(flow) - rate
            ineq = max(
                _max(np.delete(box, slack)),
                _max(thermal),
                angle_err,
                _max(abs(x[a.n : 2 * a.n]) - np.pi),
            )
            result = {
                "cost": float(obj),
                "pf": pf,
                "slack": float(max(abs(bal[a.ref].real), abs(bal[a.ref].imag))),
                "stationarity": stat,
                "fixed": fixed,
                "kkt": kkt,
                "ineq": ineq,
                "fb_box": fb_box,
                "fb_line": fb_line,
                "fb_angle": fb_angle,
                "dual_negative": negative,
                "angle_violation": angle_err,
                "max_angle": _max(abs(diff)),
                "angle_price": _max(abs(angle)),
                "priced": int(np.count_nonzero(abs(angle) > 1e-5)),
                "thermal_from": _max(thermal[: a.k]),
                "thermal_to": _max(thermal[a.k :]),
                "priced_box_overrun": float(cost_scale * np.sum(abs(z) * box)),
            }
            require(np.isfinite(list(result.values())).all(), "nonfinite residual")
            return dict(ok=angle_err == 0 and max(kkt, ineq) < 1e-5, **result)
    except (ValueError, TypeError, ArithmeticError) as exc:
        return {"ok": False, "error": str(exc)}


def controls(case, scale, x, lam_g, lam_x, angle, cost_scale, *, demand=None, cost=None):
    """Run outside timing. Require an accepted original before testing corruptions."""
    a = case
    raw = {
        "x": x,
        "lam_g": lam_g,
        "lam_x": lam_x,
        "angle": angle,
        "cost_scale": cost_scale,
        "demand": demand,
        "cost": cost,
    }
    original = verify(a, scale, **raw)
    require(original["ok"], "invalid original")
    rejected = {}

    def reject(label, **patch):
        report = verify(a, scale, **(raw | patch))
        require(not report["ok"], "missed corruption: " + label)
        rejected[label] = report

    def change(array, index, value):
        out = np.array(array)
        out[index] = value
        return out

    reject("reference", x=change(x, a.n + a.ref, 0.1))
    reject("power", x=change(x, 2 * a.n, a.hi[2 * a.n] + 0.01))
    reject("nonfinite", lam_x=change(lam_x, 0, np.nan))
    reject("from", lam_g=change(lam_g, 2 * a.n, -0.01))
    reject("to", lam_g=change(lam_g, -1, -0.01))
    reject("shape", lam_g=lam_g[:-1])
    pg = slice(2 * a.n, 2 * a.n + a.m)
    bus = a.gen[np.flatnonzero(a.hi[pg] > a.lo[pg])[0]]
    reject("balance_price", lam_g=change(lam_g, bus, lam_g[bus] + 0.1))
    reject(
        "box_price",
        lam_x=change(lam_x, a.n, lam_x[a.n] + 0.1)
        if a.ref
        else change(lam_x, a.n + 1, lam_x[a.n + 1] + 0.1),
    )
    reject("angle_price", angle=change(angle, 0, angle[0] + 0.1))
    reject("demand", demand=change(loads(a, scale), a.ref, loads(a, scale)[a.ref] + 0.1))
    reject("cost", cost=original["cost"] + 1.0)
    return rejected
