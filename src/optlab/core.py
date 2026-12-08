"""Core objects shared by every optimizer: Problem, Result and the budget-counting objective."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


class BudgetExhausted(Exception):
    """Raised internally when an optimizer asks for more evaluations than its budget."""


@dataclass
class Problem:
    """A box-constrained minimization problem.

    Parameters
    ----------
    func : callable
        Objective ``f(x) -> float`` taking a 1-D numpy array.
    lower, upper : array-like
        Box bounds, one value per variable.
    name : str
        Label used in tables and plots.
    optimum : float or None
        Known optimal value, if any. Used only for reporting the error ``f - f*``.
    """

    func: Callable[[np.ndarray], float]
    lower: np.ndarray
    upper: np.ndarray
    name: str = "problem"
    optimum: float | None = None

    def __post_init__(self) -> None:
        self.lower = np.asarray(self.lower, dtype=float).ravel()
        self.upper = np.asarray(self.upper, dtype=float).ravel()
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper must have the same length")
        if np.any(self.upper <= self.lower):
            raise ValueError("every upper bound must be greater than its lower bound")

    @property
    def dim(self) -> int:
        return self.lower.size

    @property
    def bounds(self) -> np.ndarray:
        return np.column_stack([self.lower, self.upper])

    def __call__(self, x: np.ndarray) -> float:
        return float(self.func(np.asarray(x, dtype=float)))


def as_problem(
    func: Callable | Problem,
    bounds: Sequence[Sequence[float]] | None = None,
    name: str | None = None,
) -> Problem:
    """Turn ``func`` plus ``bounds`` (list of ``(low, high)`` pairs) into a Problem."""
    if isinstance(func, Problem):
        return func
    if bounds is None:
        raise ValueError("bounds are required when func is a plain function")
    b = np.asarray(bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("bounds must be a list of (low, high) pairs")
    return Problem(func, b[:, 0], b[:, 1], name=name or getattr(func, "__name__", "problem"))


@dataclass
class Result:
    """Outcome of one optimizer run."""

    x: np.ndarray
    fun: float
    nfev: int
    optimizer: str
    problem: str
    seed: int | None
    history: np.ndarray = field(repr=False)
    time_s: float = 0.0
    error: float | None = None

    def __str__(self) -> str:
        err = "" if self.error is None else f", error={self.error:.3e}"
        return (
            f"{self.optimizer} on {self.problem}: f={self.fun:.6e}{err}, "
            f"nfev={self.nfev}, time={self.time_s:.2f}s"
        )


class Objective:
    """Wraps a Problem, counts evaluations, enforces the budget and records best-so-far."""

    def __init__(self, problem: Problem, budget: int):
        if budget < 1:
            raise ValueError("budget must be a positive integer")
        self.problem = problem
        self.budget = int(budget)
        self.nfev = 0
        self.best_f = np.inf
        self.best_x = None
        self.history = np.full(self.budget, np.nan)

    @property
    def remaining(self) -> int:
        return self.budget - self.nfev

    def __call__(self, x: np.ndarray) -> float:
        if self.nfev >= self.budget:
            raise BudgetExhausted
        x = np.clip(np.asarray(x, dtype=float), self.problem.lower, self.problem.upper)
        f = self.problem(x)
        if not np.isfinite(f):
            f = np.inf
        if f < self.best_f:
            self.best_f, self.best_x = f, x.copy()
        self.history[self.nfev] = self.best_f
        self.nfev += 1
        return f

    def batch(self, X: np.ndarray) -> np.ndarray:
        """Evaluate rows of ``X``. Stops cleanly (raises BudgetExhausted) mid-batch if needed."""
        return np.array([self(x) for x in X])


def run(algorithm: Callable, name: str, problem: Problem, budget: int, seed: int | None, **options) -> Result:
    """Run ``algorithm(obj, rng, **options)`` under a strict evaluation budget."""
    obj = Objective(problem, budget)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    try:
        algorithm(obj, rng, **options)
    except BudgetExhausted:
        pass
    elapsed = time.perf_counter() - t0
    hist = obj.history[: obj.nfev].copy()
    if obj.best_x is None:
        raise RuntimeError(f"{name} finished without evaluating the objective")
    err = None if problem.optimum is None else obj.best_f - problem.optimum
    return Result(
        x=obj.best_x, fun=obj.best_f, nfev=obj.nfev, optimizer=name, problem=problem.name,
        seed=seed, history=hist, time_s=elapsed, error=err,
    )


def uniform(rng: np.random.Generator, problem: Problem, n: int) -> np.ndarray:
    """``n`` points sampled uniformly inside the box."""
    return problem.lower + rng.random((n, problem.dim)) * (problem.upper - problem.lower)


def reflect(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Bounce points that left the box back inside it."""
    x = np.where(x < lower, 2 * lower - x, x)
    x = np.where(x > upper, 2 * upper - x, x)
    return np.clip(x, lower, upper)
