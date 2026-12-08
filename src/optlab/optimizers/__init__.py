"""Optimizer registry. Every optimizer has the same call: ``fn(problem, budget, seed, **options)``."""

from __future__ import annotations

from functools import partial
from typing import Callable

from ..core import Problem, Result, run
from . import evolutionary, local, swarm

_ALGORITHMS: dict[str, tuple[Callable, str]] = {
    "random_search":   (local.random_search,          "baseline"),
    "pso":             (swarm.pso,                    "swarm"),
    "gwo":             (swarm.gwo,                    "swarm"),
    "ga":              (evolutionary.ga,              "evolutionary"),
    "de":              (evolutionary.de,              "evolutionary"),
    "jade":            (evolutionary.jade,            "evolutionary"),
    "lshade":          (evolutionary.lshade,          "evolutionary"),
    "cmaes":           (evolutionary.cmaes,           "evolution strategy"),
    "one_plus_one_es": (evolutionary.one_plus_one_es, "evolution strategy"),
    "solis_wets":      (local.solis_wets,             "local / direct search"),
    "nelder_mead":     (local.nelder_mead,            "local / direct search"),
    "sqp":             (local.sqp,                    "gradient (finite differences)"),
}


def _make(name: str, algo: Callable) -> Callable[..., Result]:
    def optimizer(problem: Problem, budget: int = 10_000, seed: int | None = None, **options) -> Result:
        return run(algo, name, problem, budget, seed, **options)

    optimizer.__name__ = name
    optimizer.__doc__ = algo.__doc__
    return optimizer


OPTIMIZERS: dict[str, Callable[..., Result]] = {n: _make(n, a) for n, (a, _) in _ALGORITHMS.items()}
globals().update(OPTIMIZERS)


def list_optimizers(family: str | None = None) -> list[str]:
    """Names of the built-in optimizers, optionally filtered by family."""
    return [n for n, (_, fam) in _ALGORITHMS.items() if family is None or fam == family]


def get_optimizer(name: str, **options) -> Callable[..., Result]:
    """Look up an optimizer by name. Extra options are fixed, e.g. ``get_optimizer('de', F=0.7)``."""
    if name not in OPTIMIZERS:
        raise KeyError(f"unknown optimizer '{name}'. Available: {', '.join(OPTIMIZERS)}")
    fn = OPTIMIZERS[name]
    if not options:
        return fn
    wrapped = partial(fn, **options)
    wrapped.__name__ = name  # type: ignore[attr-defined]
    return wrapped


def register(name: str, family: str = "user"):
    """Decorator to add your own optimizer so ``compare`` can use it by name.

    The decorated function receives ``(obj, rng, **options)``: call ``obj(x)`` to evaluate,
    read ``obj.problem`` for bounds, and loop forever; the budget stops it.
    """

    def deco(algo: Callable) -> Callable:
        _ALGORITHMS[name] = (algo, family)
        OPTIMIZERS[name] = _make(name, algo)
        return algo

    return deco


__all__ = ["OPTIMIZERS", "list_optimizers", "get_optimizer", "register", *OPTIMIZERS]
