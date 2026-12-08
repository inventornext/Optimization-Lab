"""Swarm methods: particle swarm optimization and grey wolf optimizer."""

from __future__ import annotations

import numpy as np

from ..core import Objective, reflect, uniform


def pso(obj: Objective, rng: np.random.Generator, pop_size: int = 30, w_start: float = 0.9,
        w_end: float = 0.4, c1: float = 2.0, c2: float = 2.0, vmax_frac: float = 0.2) -> None:
    """Global-best PSO with linearly decreasing inertia weight.

    Shi and Eberhart (1998), "A modified particle swarm optimizer", IEEE ICEC.
    """
    p = obj.problem
    lo, hi = p.lower, p.upper
    vmax = vmax_frac * (hi - lo)
    X = uniform(rng, p, pop_size)
    V = rng.uniform(-vmax, vmax, X.shape)
    F = obj.batch(X)
    P, PF = X.copy(), F.copy()
    g = P[np.argmin(PF)].copy()
    iters = max(1, obj.budget // pop_size - 1)
    it = 0
    while True:
        w = w_start - (w_start - w_end) * min(it / iters, 1.0)
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = reflect(X + V, lo, hi)
        for i in range(pop_size):
            f = obj(X[i])
            if f < PF[i]:
                P[i], PF[i] = X[i], f
        g = P[np.argmin(PF)].copy()
        it += 1


def gwo(obj: Objective, rng: np.random.Generator, pop_size: int = 30) -> None:
    """Grey wolf optimizer.

    Mirjalili, Mirjalili and Lewis (2014), "Grey Wolf Optimizer", Adv. Eng. Softw. 69, 46-61.
    Note: GWO is known to be biased toward the origin; use shifted problems for a fair test.
    """
    p = obj.problem
    X = uniform(rng, p, pop_size)
    F = obj.batch(X)
    iters = max(1, obj.budget // pop_size - 1)
    it = 0
    while True:
        order = np.argsort(F)
        leaders = X[order[:3]]
        a = 2.0 - 2.0 * min(it / iters, 1.0)
        new = np.zeros_like(X)
        for L in leaders:
            A = 2 * a * rng.random(X.shape) - a
            C = 2 * rng.random(X.shape)
            new += L - A * np.abs(C * L - X)
        X = np.clip(new / 3.0, p.lower, p.upper)
        F = obj.batch(X)
        it += 1
