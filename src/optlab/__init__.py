"""Optimization-Lab: benchmark functions, optimizers and fair comparisons in a few lines.

>>> import optlab
>>> p = optlab.get_problem("rastrigin", dim=10)
>>> res = optlab.minimize(p, method="lshade", budget=20_000, seed=1)
>>> bench = optlab.compare(["pso", "de", "lshade", "cmaes"], ["sphere", "rastrigin"], runs=10)
>>> print(bench.report(reference="lshade"))
"""

from __future__ import annotations

from typing import Callable, Sequence

from .compare import Benchmark, compare, holm
from .core import Problem, Result, as_problem
from .optimizers import OPTIMIZERS, get_optimizer, list_optimizers, register
from .problems import get_problem, list_problems, suite

__version__ = "0.2.0"


def minimize(
    func: Callable | Problem,
    bounds: Sequence[Sequence[float]] | None = None,
    method: str = "lshade",
    budget: int = 10_000,
    seed: int | None = None,
    **options,
) -> Result:
    """Minimize ``func`` inside ``bounds`` with any built-in optimizer.

    ``func`` may be a plain function (then give ``bounds`` as ``[(low, high), ...]``)
    or a Problem from ``get_problem``.
    """
    return get_optimizer(method)(as_problem(func, bounds), budget=budget, seed=seed, **options)


__all__ = [
    "Benchmark", "OPTIMIZERS", "Problem", "Result", "as_problem", "compare", "get_optimizer",
    "get_problem", "holm", "list_optimizers", "list_problems", "minimize", "register", "suite",
]
