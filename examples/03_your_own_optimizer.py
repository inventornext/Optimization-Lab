"""Add your own optimizer and compare it against the built-in ones.

Your function gets ``obj`` and ``rng``. Call ``obj(x)`` to evaluate a point, read bounds from
``obj.problem.lower`` / ``obj.problem.upper``, and just keep going: the library stops your
loop when the evaluation budget is used, so every method gets exactly the same budget.
"""

import numpy as np

import optlab


@optlab.register("hill_climber")
def hill_climber(obj, rng, step=0.1):
    p = obj.problem
    width = p.upper - p.lower
    x = p.lower + rng.random(p.dim) * width
    fx = obj(x)
    while True:
        y = np.clip(x + step * width * rng.standard_normal(p.dim), p.lower, p.upper)
        fy = obj(y)
        if fy < fx:
            x, fx = y, fy
        else:
            step *= 0.99
        if step < 1e-8:  # restart
            x, step = p.lower + rng.random(p.dim) * width, 0.1
            fx = obj(x)


bench = optlab.compare(["hill_climber", "pso", "de", "cmaes"],
                       ["sphere", "rastrigin", "ackley"], budget=10_000, runs=10)
print(bench.report(reference="hill_climber"))
