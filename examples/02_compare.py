"""Compare several optimizers on several problems with equal budgets and shared seeds."""

import matplotlib.pyplot as plt

import optlab

bench = optlab.compare(
    optimizers=["pso", "gwo", "de", "jade", "lshade", "cmaes", "nelder_mead"],
    problems=["sphere", "rosenbrock", "rastrigin", "ackley", "schwefel", "griewank"],
    dim=10,
    budget=20_000,
    runs=15,
)

print(bench.report(reference="lshade"))
bench.to_csv("results.csv")

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, prob in zip(axes.flat, bench.problems):
    bench.plot_convergence(prob, ax=ax)
fig.tight_layout()
fig.savefig("convergence.png", dpi=150)
