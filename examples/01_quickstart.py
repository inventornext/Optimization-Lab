"""Minimize one benchmark function and your own function."""

import numpy as np

import optlab

# 1. A built-in benchmark (optimum shifted to a random point, so no method gets a free ride)
problem = optlab.get_problem("rastrigin", dim=10)
result = optlab.minimize(problem, method="lshade", budget=20_000, seed=1)
print(result)


# 2. Your own function: give it bounds as (low, high) pairs
def my_cost(x):
    return np.sum((x - 0.5) ** 2) + 0.1 * np.sum(np.abs(x))


result = optlab.minimize(my_cost, bounds=[(-2, 2)] * 5, method="cmaes", budget=5_000, seed=0)
print(result.x.round(4), result.fun)
