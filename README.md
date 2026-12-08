# Optimization-Lab

**Benchmark functions, black-box optimizers and fair statistical comparison in a few lines of Python.**

[![tests](https://github.com/inventornext/Optimization-Lab/actions/workflows/tests.yml/badge.svg)](https://github.com/inventornext/Optimization-Lab/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24961874.svg)](https://doi.org/10.5281/zenodo.24961874)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Many papers compare optimizers in ways that are hard to trust: different budgets, different
starting points, functions whose optimum sits at the origin, and no statistics. Optimization-Lab
makes the fair version the easy version:

- every optimizer has the **same call** and gets the **same evaluation budget**, enforced by the library;
- run `r` uses the **same seed** for every method;
- benchmark functions are **shifted** by default, so methods biased toward the centre of the box get no free advantage;
- results come with **average ranks, Friedman test and Wilcoxon rank-sum with Holm correction**.

## Install

```bash
git clone https://github.com/inventornext/Optimization-Lab.git
cd Optimization-Lab
pip install -e ".[plot]"
```

Only NumPy and SciPy are required. Matplotlib and pandas are needed for plots and tables.

## Thirty-second tour

```python
import optlab

# one function, one method
p = optlab.get_problem("rastrigin", dim=10)
res = optlab.minimize(p, method="lshade", budget=20_000, seed=1)
print(res)

# your own function
res = optlab.minimize(lambda x: sum((x - 1) ** 2), bounds=[(-5, 5)] * 4, method="cmaes")

# which method is best?
bench = optlab.compare(
    ["pso", "de", "jade", "lshade", "cmaes"],
    ["sphere", "rosenbrock", "rastrigin", "ackley"],
    dim=10, budget=20_000, runs=25,
)
print(bench.report(reference="lshade"))
bench.plot_convergence("rastrigin_shifted_d10")
```

`report()` prints the mean error table, average ranks and win/tie/loss counts. The output of the
code above:

```
Budget 20000 evaluations, 25 runs per pair

mean f - f*                    pso        de      jade    lshade     cmaes
sphere_shifted_d10       1.62e-15  1.86e-14  2.44e-28* 2.42e-16  9.10e-20
rosenbrock_shifted_d10   1.63e+01  4.50e+01  8.98e-01  1.05e-01* 1.11e-01
rastrigin_shifted_d10    5.51e+00  6.42e+00  0.00e+00* 5.40e-06  9.20e+00
ackley_shifted_d10       1.18e-08  2.61e-10  5.84e-15* 2.18e-09  1.22e-10

Average rank (1 = best):
  jade              1.50
  de                2.75
  cmaes             3.00
  lshade            3.25
  pso               4.50

lshade vs others, win/tie/loss (rank-sum + Holm, alpha 0.05):
  pso               3/1/0
  de                2/2/0
  jade              0/2/2
  cmaes             1/2/1
```

## What is inside

### Optimizers

| Name | Method | Reference |
|---|---|---|
| `random_search` | Uniform random sampling (sanity baseline) | |
| `pso` | Particle swarm, decreasing inertia | Shi and Eberhart, 1998 |
| `gwo` | Grey wolf optimizer | Mirjalili et al., 2014 |
| `ga` | Real-coded GA, SBX + polynomial mutation | Deb and Agrawal, 1995 |
| `de` | Differential evolution, rand/1/bin or best/1/bin | Storn and Price, 1997 |
| `jade` | Adaptive DE with archive | Zhang and Sanderson, 2009 |
| `lshade` | SHADE with linear population reduction | Tanabe and Fukunaga, 2014 |
| `cmaes` | CMA-ES with restarts | Hansen, 2016 |
| `one_plus_one_es` | (1+1)-ES, 1/5th success rule, restarts | Rechenberg, 1973 |
| `solis_wets` | Adaptive random local search, restarts | Solis and Wets, 1981 |
| `nelder_mead` | Simplex (SciPy), restarts | Nelder and Mead, 1965 |
| `sqp` | SLSQP with finite differences (SciPy), restarts | Kraft, 1988 |

Every optimizer is called as `optimizer(problem, budget, seed, **options)` and returns a
`Result` with `x`, `fun`, `error`, `nfev`, `history` (best-so-far after each evaluation) and `time_s`.
Options change parameters, for example `optlab.minimize(p, method="de", F=0.7, CR=0.5)`.

### Benchmark functions

`sphere`, `ellipsoid`, `sum_squares`, `zakharov` (unimodal), `rosenbrock` (valley),
`rastrigin`, `ackley`, `griewank`, `schwefel`, `levy`, `styblinski_tang`, `alpine` (multimodal).
All have a known optimum, so results are reported as the error `f - f*`.

```python
optlab.list_problems()                 # all names
optlab.list_problems("multimodal")     # by type
optlab.get_problem("ackley", dim=30, shift=False)
optlab.suite(dim=20)                   # all of them as a list
```

Any function can be used by wrapping it in a `Problem`:

```python
problem = optlab.Problem(my_func, lower=[0, 0, 10], upper=[5, 5, 200], name="my_design")
```

`examples/04_engineering_problem.py` shows the pressure vessel design problem with a penalty.

## Add your own optimizer

Write a loop that calls `obj(x)` and never worry about the budget: the library stops it.

```python
@optlab.register("hill_climber")
def hill_climber(obj, rng, step=0.1):
    p = obj.problem
    x = p.lower + rng.random(p.dim) * (p.upper - p.lower)
    fx = obj(x)
    while True:
        y = x + step * (p.upper - p.lower) * rng.standard_normal(p.dim)
        fy = obj(y)            # points are clipped to the box automatically
        if fy < fx:
            x, fx = y, fy

bench = optlab.compare(["hill_climber", "de", "cmaes"], ["sphere", "rastrigin"])
```

This is the fastest way to test a new metaheuristic against strong baselines on equal terms.

## Statistics and output

```python
bench.table("median")          # problems x optimizers (pandas DataFrame)
bench.ranks()                  # average rank per optimizer
bench.friedman()               # Friedman test across problems
bench.wilcoxon("lshade")       # p-values, Holm-adjusted, with + / = / - verdicts
bench.score("lshade")          # {'de': '3/1/0', ...} win/tie/loss
bench.plot_convergence(name)   # median curve with interquartile band
bench.plot_box(name)
bench.to_csv("results.csv")    # one row per run
```

## Good practice this library follows

1. Count every function evaluation, including finite-difference gradients in SQP.
2. Restart local methods until the budget is used, so they are not judged on one start.
3. Shift optima away from the centre of the box.
4. Report medians and rank-based tests, not only the best run.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Citing

If this library helps your work, please cite it (GitHub also shows a "Cite this repository" button):

> Pandey, G. K. (2026). *Optimization-Lab: fair, reproducible benchmarking of black-box optimizers in Python* (Version 0.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24961874

```bibtex
@software{pandey_optimization_lab_2026,
  author    = {Pandey, Ganesh Kumar},
  title     = {Optimization-Lab: fair, reproducible benchmarking of black-box optimizers in Python},
  year      = {2026},
  version   = {0.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24961874},
  url       = {https://github.com/inventornext/Optimization-Lab}
}
```

## License

MIT, see [LICENSE](LICENSE).
