"""Classical benchmark functions, all written for minimization with known optimum.

Each entry in ``FUNCTIONS`` stores the function, its usual search box and its optimal value.
``get_problem`` can shift the optimum to a random point so that methods with a bias
toward the centre or the origin of the box get no free advantage.
"""

from __future__ import annotations

import numpy as np

from ..core import Problem


def sphere(x):
    return np.sum(x**2)


def ellipsoid(x):
    d = x.size
    w = 10.0 ** (6.0 * np.arange(d) / max(d - 1, 1))
    return np.sum(w * x**2)


def sum_squares(x):
    return np.sum(np.arange(1, x.size + 1) * x**2)


def zakharov(x):
    s = np.sum(0.5 * np.arange(1, x.size + 1) * x)
    return np.sum(x**2) + s**2 + s**4


def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def rastrigin(x):
    return 10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2 * np.pi * x))


def ackley(x):
    d = x.size
    return (
        -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / d))
        - np.exp(np.sum(np.cos(2 * np.pi * x)) / d)
        + 20.0
        + np.e
    )


def griewank(x):
    i = np.arange(1, x.size + 1)
    return 1.0 + np.sum(x**2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)))


def schwefel(x):
    return 418.9828872724338 * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x))))


def levy(x):
    w = 1.0 + (x - 1.0) / 4.0
    return (
        np.sin(np.pi * w[0]) ** 2
        + np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
        + (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    )


def styblinski_tang(x):
    return 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x) + 39.16616570377142 * x.size


def alpine(x):
    return np.sum(np.abs(x * np.sin(x) + 0.1 * x))


# name: (function, lower, upper, optimum, location of optimum in unshifted form, type)
FUNCTIONS = {
    "sphere":          (sphere,          -100.0,  100.0, 0.0, 0.0,           "unimodal"),
    "ellipsoid":       (ellipsoid,       -100.0,  100.0, 0.0, 0.0,           "unimodal"),
    "sum_squares":     (sum_squares,      -10.0,   10.0, 0.0, 0.0,           "unimodal"),
    "zakharov":        (zakharov,          -5.0,   10.0, 0.0, 0.0,           "unimodal"),
    "rosenbrock":      (rosenbrock,       -30.0,   30.0, 0.0, 1.0,           "valley"),
    "rastrigin":       (rastrigin,         -5.12,   5.12, 0.0, 0.0,          "multimodal"),
    "ackley":          (ackley,           -32.768, 32.768, 0.0, 0.0,         "multimodal"),
    "griewank":        (griewank,        -600.0,  600.0, 0.0, 0.0,           "multimodal"),
    "schwefel":        (schwefel,        -500.0,  500.0, 0.0, 420.968746,    "multimodal"),
    "levy":            (levy,             -10.0,   10.0, 0.0, 1.0,           "multimodal"),
    "styblinski_tang": (styblinski_tang,   -5.0,    5.0, 0.0, -2.903534,     "multimodal"),
    "alpine":          (alpine,           -10.0,   10.0, 0.0, 0.0,           "multimodal"),
}

# Functions whose optimum is a property of the landscape itself and should not be shifted.
_NO_SHIFT = {"schwefel", "styblinski_tang"}


def list_problems(kind: str | None = None) -> list[str]:
    """Names of the built-in functions, optionally filtered by type."""
    return [k for k, v in FUNCTIONS.items() if kind is None or v[5] == kind]


def get_problem(name: str, dim: int = 10, shift: bool = True, seed: int = 0) -> Problem:
    """Build a benchmark Problem.

    Parameters
    ----------
    name : str
        One of ``list_problems()``.
    dim : int
        Number of variables (at least 2).
    shift : bool
        Move the optimum to a random point inside the central 80% of the box.
        Ignored for Schwefel and Styblinski-Tang, whose optima are already off-centre.
    seed : int
        Seed for the shift vector, so every method sees the same shifted problem.
    """
    if name not in FUNCTIONS:
        raise KeyError(f"unknown problem '{name}'. Available: {', '.join(FUNCTIONS)}")
    if dim < 2:
        raise ValueError("dim must be at least 2")
    func, lo, hi, fstar, xstar, _ = FUNCTIONS[name]
    lower, upper = np.full(dim, lo), np.full(dim, hi)

    if shift and name not in _NO_SHIFT:
        rng = np.random.default_rng(10_000 + seed)
        margin = 0.1 * (hi - lo)
        target = rng.uniform(lo + margin, hi - margin, dim)
        offset = target - xstar

        def f(x, _f=func, _o=offset):
            return _f(x - _o)

        label = f"{name}_shifted"
    else:
        f = func
        label = name
    return Problem(f, lower, upper, name=f"{label}_d{dim}", optimum=fstar)


def suite(names=None, dim: int = 10, shift: bool = True, seed: int = 0) -> list[Problem]:
    """A list of problems, all functions by default."""
    return [get_problem(n, dim, shift, seed) for n in (names or list_problems())]
