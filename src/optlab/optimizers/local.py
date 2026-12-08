"""Baselines and local methods: random search, Solis-Wets, Nelder-Mead and SQP.

Nelder-Mead and SQP call SciPy and restart from new random points until the budget is used,
so they are compared on the same evaluation budget as the population methods.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize as _sp_minimize

from ..core import Objective, reflect, uniform


def random_search(obj: Objective, rng: np.random.Generator, batch: int = 100) -> None:
    """Uniform random sampling. Any method that cannot beat this is not learning anything."""
    while True:
        obj.batch(uniform(rng, obj.problem, batch))


def solis_wets(obj: Objective, rng: np.random.Generator, rho0: float = 0.1, rho_min: float = 1e-8,
               expand_after: int = 5, contract_after: int = 3) -> None:
    """Solis-Wets adaptive random local search with bias vector, restarted on collapse.

    Solis and Wets (1981), "Minimization by random search techniques", Math. Oper. Res. 6(1).
    """
    p = obj.problem
    width = p.upper - p.lower
    while True:
        x = uniform(rng, p, 1)[0]
        fx = obj(x)
        rho, bias = rho0, np.zeros(p.dim)
        succ = fail = 0
        while rho > rho_min:
            dev = rng.normal(0, rho, p.dim) * width
            y = reflect(x + bias + dev, p.lower, p.upper)
            fy = obj(y)
            if fy < fx:
                x, fx = y, fy
                bias = 0.2 * bias + 0.4 * (dev + bias)
                succ, fail = succ + 1, 0
            else:
                y2 = reflect(x - bias - dev, p.lower, p.upper)
                fy2 = obj(y2)
                if fy2 < fx:
                    x, fx = y2, fy2
                    bias = bias - 0.4 * (dev + bias)
                    succ, fail = succ + 1, 0
                else:
                    bias = 0.5 * bias
                    succ, fail = 0, fail + 1
            if succ >= expand_after:
                rho, succ = 2 * rho, 0
            elif fail >= contract_after:
                rho, fail = 0.5 * rho, 0


def _scipy_restarts(obj: Objective, rng: np.random.Generator, method: str, options: dict) -> None:
    p = obj.problem
    bounds = list(zip(p.lower, p.upper))
    while obj.remaining > 0:
        x0 = uniform(rng, p, 1)[0]
        opts = dict(options)
        if method == "Nelder-Mead":
            opts["maxfev"] = obj.remaining
        _sp_minimize(obj, x0, method=method, bounds=bounds, options=opts)


def nelder_mead(obj: Objective, rng: np.random.Generator, xatol: float = 1e-10,
                fatol: float = 1e-12) -> None:
    """Nelder-Mead simplex (SciPy, bounded), random restarts until the budget is used.

    Nelder and Mead (1965), The Computer Journal 7(4), 308-313.
    """
    _scipy_restarts(obj, rng, "Nelder-Mead", {"xatol": xatol, "fatol": fatol, "adaptive": True})


def sqp(obj: Objective, rng: np.random.Generator, ftol: float = 1e-10) -> None:
    """Sequential quadratic programming (SciPy SLSQP, finite-difference gradients), with restarts.

    Kraft (1988), "A software package for sequential quadratic programming", DFVLR-FB 88-28.
    Finite differences cost ``dim`` evaluations per gradient; these count toward the budget.
    """
    _scipy_restarts(obj, rng, "SLSQP", {"ftol": ftol, "maxiter": 10_000})
