# Copyright (c) 2026 Hugo Polloli
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Two generators joined by a lossless line with a binding angle limit."""

from .matcase import convert
from .solver import Solver

SAMPLE = b"""
function mpc = two_bus
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
1 3 0 0 0 0 1 1 0 110 1 1.05 0.95;
2 2 100 10 0 0 1 1 0 110 1 1.05 0.95;
];
mpc.gen = [
1 0 0 100 -100 1 100 1 200 0;
2 0 0 100 -100 1 100 1 200 0;
];
mpc.gencost = [
2 0 0 2 10 0;
2 0 0 2 30 0;
];
mpc.branch = [
1 2 0 0.1 0 200 200 200 0 0 1 -2.8647889756541165 2.8647889756541165;
];
"""


def example(reverse=False):
    raw = SAMPLE.replace(b"1 2 0 0.1", b"2 1 0 0.1") if reverse else SAMPLE
    return convert(raw)[:3]


if __name__ == "__main__":
    g, b, d = example()
    point, audit, path = Solver(g, b).solve(d)
    if point is None:
        raise RuntimeError((audit, path))
    print(
        "Pg",
        point.x[4:6],
        "signed angle price",
        point.angle[0],
        "cost",
        audit["cost"],
        "KKT",
        audit["kkt"],
    )
