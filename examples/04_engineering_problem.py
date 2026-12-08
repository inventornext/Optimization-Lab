"""A constrained engineering problem handled with a penalty: the pressure vessel design.

Sandgren (1990); variables are shell thickness, head thickness, inner radius and length.
Thicknesses are treated as continuous here for simplicity.
"""

import numpy as np

import optlab


def pressure_vessel(x):
    ts, th, r, L = x
    cost = 0.6224 * ts * r * L + 1.7781 * th * r**2 + 3.1661 * ts**2 * L + 19.84 * ts**2 * r
    g = [
        -ts + 0.0193 * r,
        -th + 0.00954 * r,
        -np.pi * r**2 * L - 4 / 3 * np.pi * r**3 + 1_296_000,
        L - 240,
    ]
    penalty = sum(max(0.0, gi) ** 2 for gi in g)
    return cost + 1e6 * penalty


problem = optlab.Problem(pressure_vessel, lower=[0.0625, 0.0625, 10, 10],
                         upper=[6.1875, 6.1875, 200, 200], name="pressure_vessel")

bench = optlab.compare(["pso", "de", "lshade", "cmaes", "sqp"], [problem], budget=20_000, runs=10)
print(bench.report())
