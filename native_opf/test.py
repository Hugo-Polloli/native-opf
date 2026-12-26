# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Offline behavior checks using the two-bus example."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from .audit import verify
from .checks import negative
from .matcase import convert
from .example import example, SAMPLE
from .solver import Solver, _transformer_start


class Tests(unittest.TestCase):
    def test_signed_prices(self):
        for reverse in [False, True]:
            g, b, d = example(reverse)
            p, a, _ = Solver(g, b).solve(d)
            self.assertIsNotNone(p, a)
            # Cheap export is limited by the angle and both voltage ceilings.
            self.assertAlmostEqual(p.x[4], 1.05**2 * np.sin(0.05) / 0.1, places=5)
            self.assertAlmostEqual(p.x[5], 1 - p.x[4], places=6)
            self.assertGreater((-1 if reverse else 1) * p.angle[0], 1)
            self.assertEqual(len(negative(g, b, p, d)), 11)
            va = p.x[g.nb : 2 * g.nb]
            cap = abs(va[0] - va[1]) - 1e-10
            self.assertFalse(verify(g, p, d, np.array([[-cap, cap]]), p.angle)["ok"])

    def test_failure_reset(self):
        g, b, d = example()
        p, _, _ = Solver(g, b).solve(d)
        before = copy.deepcopy(p)
        solver = Solver(g, b, p, d)
        first, _, _ = solver.solve(d)
        bad = d.copy()
        bad[-1] = 50.0
        with patch.object(solver.lib, "order", side_effect=AssertionError):
            failed, _, steps = solver.solve(bad)
            self.assertIsNone(failed)
            self.assertEqual([x["method"] for x in steps], ["warm", "cold", "recovery"])
            second, _, _ = solver.solve(d)
        for k in vars(p):
            np.testing.assert_array_equal(getattr(p, k), getattr(before, k))
            np.testing.assert_array_equal(getattr(first, k), getattr(second, k))

    def test_recovery(self):
        g, b, d = example()
        plan = Solver(g, b)
        p, trace = plan._attempt(d, _transformer_start(g, d), 1.0, 128, recovery=True)
        self.assertIsNotNone(p, trace)
        self.assertTrue(verify(g, p, d, b, p.angle)["ok"])
        self.assertGreater(p.angle[0], 1)

    def test_recovery_after_rejected_cold(self):
        g, b, d = example()
        plan = Solver(g, b)
        actual = plan._attempt

        def reject_first(*args, **kwargs):
            if not kwargs["recovery"]:
                return None, [float("inf")]
            return actual(*args, **kwargs)

        with patch.object(plan, "_attempt", side_effect=reject_first):
            point, audit, attempts = plan.solve(d)
        self.assertTrue(audit["ok"])
        self.assertTrue(verify(g, point, d, b, point.angle)["ok"])
        self.assertEqual([a["method"] for a in attempts], ["cold", "recovery"])

    def test_reject(self):
        g, b, d = example()
        for bad in [b * 0, b * np.nan, b.ravel()]:
            with self.assertRaises(ValueError):
                Solver(g, bad)
        with self.assertRaises(ValueError):
            Solver(g, b).solve(d * np.nan)

    def test_bad_transformer_inputs(self):
        for name, value in (("tap_ratio", []), ("shift_rad", []),
                            ("tap_ratio", [0.0]), ("shift_rad", [np.nan])):
            g, b, _ = example()
            setattr(g, name, np.array(value))
            with self.assertRaises(ValueError):
                Solver(g, b)

    def test_bad_line_shape(self):
        g, b, d = example()
        g.ne += 1
        g.has_rate_mask = np.ones(g.ne, dtype=bool)
        with self.assertRaises(ValueError):
            Solver(g, np.tile(b, (2, 1)))

    def test_reject_unsupported_data(self):
        for raw in [
            SAMPLE + b"mpc.dcline=[1 2];",
            SAMPLE.replace(b"1 3 0", b"1 1 0"),
            SAMPLE.replace(b"2 0 0 2 10", b"1 0 0 2 10"),
        ]:
            with self.assertRaises(ValueError):
                convert(raw)

    def test_transformer(self):
        raw = SAMPLE.replace(b"0 0 1 -", b"1.03 2 1 -")
        g, b, d, info = convert(raw)
        self.assertAlmostEqual(g.shift_rad[0], np.deg2rad(2))
        self.assertAlmostEqual(g.tap_ratio[0], 1.03)
        plan = Solver(g, b)
        p_standalone = _transformer_start(g, d)
        p_plan = plan._fast_transformer_start(d)
        np.testing.assert_allclose(p_standalone.x, p_plan.x, rtol=1e-12, atol=1e-12)
        p, a, _ = plan.solve(d)
        self.assertIsNotNone(p, a)
        self.assertEqual(a["angle_violation"], 0.0)

    def test_reject_island(self):
        old = b"2 2 100 10 0 0 1 1 0 110 1 1.05 0.95;\n];"
        island = SAMPLE.replace(
            old,
            b"2 2 100 10 0 0 1 1 0 110 1 1.05 0.95;\n"
            b"3 1 0 0 0 0 1 1 0 110 1 1.05 0.95;\n];",
        )
        self.assertNotEqual(island, SAMPLE)
        with self.assertRaises(ValueError):
            convert(island)

    def test_thread_count_switch(self):
        import os
        from types import SimpleNamespace

        # Construct a 72x72 (5,184-bus) 2D meshed grid so fill-in exceeds the
        # supernodal parallel work threshold and actually exercises ThreadPool
        # across 8 -> 16 -> 8 -> 1 thread switches.
        side = 72
        n = side * side
        f_list = []
        t_list = []
        for r in range(side):
            for c in range(side):
                u = r * side + c
                if c + 1 < side:
                    f_list.append(u)
                    t_list.append(u + 1)
                if r + 1 < side:
                    f_list.append(u)
                    t_list.append(u + side)
        f = np.array(f_list, dtype=np.int64)
        t = np.array(t_list, dtype=np.int64)
        m = len(f)
        r_pu = np.full(m, 0.005, dtype=np.float64)
        x_pu = np.full(m, 0.05, dtype=np.float64)
        b_pu = np.full(m, 0.002, dtype=np.float64)
        tap = np.ones(m, dtype=np.float64)
        shift = np.zeros(m, dtype=np.float64)
        y = 1.0 / (r_pu + 1j * x_pu)
        diag = y + 0.5j * b_pu
        rate = np.full(m, 5.0, dtype=np.float64)
        gen_bus = np.array(
            [r * side + c for r in range(0, side, 6) for c in range(0, side, 6)],
            dtype=np.int64,
        )
        ng = len(gen_bus)
        c1 = np.linspace(1000.0, 2000.0, ng, dtype=np.float64)
        c2 = np.full(ng, 50.0, dtype=np.float64)
        g = SimpleNamespace(
            nb=n, ng=ng, ne=m, base_mva=100.0,
            cost_scale=float(np.abs(np.c_[c2, c1]).max()),
            slack_idx=np.array([0], dtype=np.int64),
            non_slack_mask=np.arange(n) != 0,
            gen_bus_idx=gen_bus, f_idx=f, t_idx=t,
            r_pu=r_pu, x_pu=x_pu, b_pu=b_pu,
            tap_ratio=tap, shift_rad=shift,
            rate_a=rate, rate_a_sq=rate**2,
            has_rate_mask=np.ones(m, dtype=bool),
            gs_pu=np.zeros(n), bs_pu=np.zeros(n),
            vm_min=np.full(n, 0.94), vm_max=np.full(n, 1.06),
            pg_min=np.zeros(ng), pg_max=np.full(ng, 2.5),
            qg_min=np.full(ng, -1.5), qg_max=np.full(ng, 1.5),
            free_pg_mask=np.ones(ng, dtype=bool),
            free_qg_mask=np.ones(ng, dtype=bool),
            c2=c2, c1=c1, c0=np.zeros(ng),
            Gff=diag.real, Bff=diag.imag,
            Gft=(-y).real, Bft=(-y).imag,
            Gtf=(-y).real, Btf=(-y).imag,
            Gtt=diag.real, Btt=diag.imag,
        )
        b = np.tile(np.array([[-0.5, 0.5]], dtype=np.float64), (m, 1))
        d = np.r_[np.full(n, 0.02), np.full(n, 0.005)]

        prev = os.environ.get("OPF_THREADS")
        try:
            costs = []
            for threads in ("8", "16", "8", "1"):
                os.environ["OPF_THREADS"] = threads
                p, a, _ = Solver(g, b).solve(d)
                self.assertIsNotNone(p, a)
                self.assertTrue(verify(g, p, d, b, p.angle)["ok"])
                costs.append(a["cost"])
            for c in costs[1:]:
                self.assertAlmostEqual(c, costs[0], places=6)
        finally:
            if prev is None:
                os.environ.pop("OPF_THREADS", None)
            else:
                os.environ["OPF_THREADS"] = prev

    def test_unbounded_va_over_pi(self):
        # 5-bus chain with four -55 deg phase shifters -> true optimum has |va| > pi.
        raw = b"""
function mpc = chain_over_pi
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
1 3 0 0 0 0 1 1 0 110 1 1.05 0.95;
2 1 10 2 0 0 1 1 0 110 1 1.05 0.95;
3 1 10 2 0 0 1 1 0 110 1 1.05 0.95;
4 1 10 2 0 0 1 1 0 110 1 1.05 0.95;
5 1 20 4 0 0 1 1 0 110 1 1.05 0.95;
];
mpc.gen = [
1 50 0 100 -100 1 100 1 200 0;
];
mpc.gencost = [
2 0 0 3 0.01 30 0;
];
mpc.branch = [
1 2 0.01 0.1 0 200 200 200 1 -55 1 -80 80;
2 3 0.01 0.1 0 200 200 200 1 -55 1 -80 80;
3 4 0.01 0.1 0 200 200 200 1 -55 1 -80 80;
4 5 0.01 0.1 0 200 200 200 1 -55 1 -80 80;
];
"""
        g, b, d, _ = convert(raw)
        p, a, _ = Solver(g, b).solve(d)
        self.assertIsNotNone(p, a)
        self.assertTrue(a["ok"])
        va = p.x[g.nb : 2 * g.nb]
        self.assertGreater(float(np.max(np.abs(va))), np.pi)
        self.assertLess(float(np.max(np.abs(p.lam_x[g.nb + 1 : 2 * g.nb]))), 1e-12)

    def test_cancellation_free_fb(self):
        raw = SAMPLE.replace(b"200 200 200", b"1e8 1e8 1e8")
        g, b, d, _ = convert(raw)
        p, a, _ = Solver(g, b).solve(d)
        self.assertIsNotNone(p, a)
        self.assertTrue(a["ok"])
        q = copy.deepcopy(p)
        q.lam_g[2 * g.nb] = 5e-5
        rep = verify(g, q, d, b, q.angle)
        self.assertFalse(rep["ok"])
        self.assertAlmostEqual(rep["fb_line"], 5e-5, places=8)

    def test_asymmetric_2x2_admittance(self):
        g, b, d = example()
        # Add asymmetric iron-core conductance/susceptance (from-side != to-side).
        g.Gff = g.Gff + 0.015
        g.Bff = g.Bff - 0.030
        g.Gtt = g.Gtt + 0.004
        g.Btt = g.Btt + 0.010
        p, a, _ = Solver(g, b).solve(d)
        self.assertIsNotNone(p, a)
        self.assertTrue(a["ok"])
        self.assertLess(a["kkt"], 1e-6)

    def test_fixed_gen_excluded_from_cost_scale_and_rejects(self):
        raw_quad = SAMPLE.replace(b"2 0 0 2 10 0;", b"2 0 0 3 0 10 0;").replace(
            b"2 0 0 2 30 0;", b"2 0 0 3 0 30 0;"
        )
        raw = raw_quad.replace(
            b"2 0 0 100 -100 1 100 1 200 0;\n];",
            b"2 0 0 100 -100 1 100 1 200 0;\n1 20 0 10 -10 1 100 1 20 20;\n];",
        ).replace(
            b"2 0 0 3 0 30 0;\n];",
            b"2 0 0 3 0 30 0;\n2 0 0 3 1000 1e6 0;\n];",
        )
        g, b, d, _ = convert(raw)
        self.assertAlmostEqual(g.cost_scale, 3000.0, places=6)
        p, a, _ = Solver(g, b).solve(d)
        self.assertIsNotNone(p, a)
        self.assertTrue(a["ok"])

        # Concave c2 < 0 rejected cleanly
        concave = raw_quad.replace(b"2 0 0 3 0 10 0;", b"2 0 0 3 -5 10 0;")
        with self.assertRaisesRegex(ValueError, "concave"):
            convert(concave)

        # Bus ID >= 2^63 rejected cleanly with ValueError (not int64 overflow AssertionError)
        huge_id = SAMPLE.replace(b"\n2 2 100", b"\n1e20 2 100").replace(
            b"\n2 0 0 100", b"\n1e20 0 0 100"
        ).replace(b"1 2 0 0.1", b"1 1e20 0 0.1")
        with self.assertRaisesRegex(ValueError, "bad bus id"):
            convert(huge_id)

    def test_wrapped_phase_shift_stiff_start_and_guards(self):
        # 360 deg phase shift wraps to 0 and solves cleanly
        raw360 = SAMPLE.replace(b"0 0 1 -", b"1 360 1 -")
        g360, b360, d360, _ = convert(raw360)
        p, a, _ = Solver(g360, b360).solve(d360)
        self.assertIsNotNone(p, a)
        self.assertTrue(a["ok"])

        # Ultra-stiff line (r=0, x=1e-9) must not cache NaN in transformer start
        stiff = SAMPLE.replace(b"1 2 0 0.1", b"1 2 0 1e-9")
        gs, bs, ds, _ = convert(stiff)
        s = Solver(gs, bs)
        st = s._fast_transformer_start(ds)
        self.assertTrue(np.isfinite(st.x).all())
        self.assertTrue(np.isfinite(_transformer_start(gs, ds).x).all())

        # Malformed array lengths in _transformer_start rejected before FFI
        g_bad, _, d_bad = example()
        g_bad.tap_ratio = np.array([], dtype=np.float64)
        with self.assertRaises(ValueError):
            _transformer_start(g_bad, d_bad)

        # NaN start in _attempt never falsely converges (k=0)
        g, b, d = example()
        sol = Solver(g, b)
        nan_pt = _transformer_start(g, d)
        nan_pt.x[:] = np.nan
        pt_nan, _ = sol._attempt(d, nan_pt, 0.2, 16)
        self.assertIsNone(pt_nan)

        # Shallow/deep copy of Solver forbidden
        with self.assertRaises(TypeError):
            copy.copy(sol)
        with self.assertRaises(TypeError):
            copy.deepcopy(sol)


if __name__ == "__main__":
    unittest.main(verbosity=2)
