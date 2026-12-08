"""Fair, reproducible comparison of optimizers: same budget, same seeds, same problems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats

from .core import Problem, Result
from .optimizers import get_optimizer
from .problems import get_problem


def _resolve_optimizers(optimizers) -> list[tuple[str, Callable]]:
    out = []
    for o in optimizers:
        if isinstance(o, str):
            out.append((o, get_optimizer(o)))
        elif isinstance(o, tuple):
            out.append(o)
        else:
            out.append((getattr(o, "__name__", repr(o)), o))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError("optimizer names must be unique; pass (name, fn) tuples to rename")
    return out


def _resolve_problems(problems, dim: int, shift: bool) -> list[Problem]:
    if isinstance(problems, (str, Problem)):
        problems = [problems]
    return [p if isinstance(p, Problem) else get_problem(p, dim, shift) for p in problems]


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


@dataclass
class Benchmark:
    """All runs of a comparison, with helpers for tables, statistics and plots."""

    results: list[Result]
    budget: int
    runs: int
    optimizers: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def values(self, optimizer: str, problem: str) -> np.ndarray:
        """Final error (or objective value if the optimum is unknown) of every run."""
        return np.array([
            r.error if r.error is not None else r.fun
            for r in self.results if r.optimizer == optimizer and r.problem == problem
        ])

    # ---------- tables ----------
    def summary(self) -> list[dict]:
        rows = []
        for prob in self.problems:
            for opt in self.optimizers:
                v = self.values(opt, prob)
                t = [r.time_s for r in self.results if r.optimizer == opt and r.problem == prob]
                rows.append({
                    "problem": prob, "optimizer": opt, "mean": v.mean(), "std": v.std(ddof=1) if v.size > 1 else 0.0,
                    "median": np.median(v), "best": v.min(), "worst": v.max(), "time_s": float(np.mean(t)),
                })
        return rows

    def table(self, stat: str = "mean"):
        """Problems x optimizers table of one statistic. Returns a pandas DataFrame if pandas is installed."""
        rows = self.summary()
        grid = {p: {r["optimizer"]: r[stat] for r in rows if r["problem"] == p} for p in self.problems}
        try:
            import pandas as pd

            return pd.DataFrame(grid).T[self.optimizers]
        except ImportError:
            return grid

    def ranks(self) -> dict[str, float]:
        """Average rank of each optimizer across problems (by median error, 1 = best)."""
        R = []
        for prob in self.problems:
            med = [np.median(self.values(o, prob)) for o in self.optimizers]
            R.append(stats.rankdata(med))
        avg = np.mean(R, axis=0)
        return dict(sorted(zip(self.optimizers, avg), key=lambda kv: kv[1]))

    def friedman(self):
        """Friedman test over problems (needs at least 3 optimizers and 2 problems)."""
        if len(self.optimizers) < 3 or len(self.problems) < 2:
            raise ValueError("Friedman test needs >= 3 optimizers and >= 2 problems")
        cols = [[np.median(self.values(o, p)) for p in self.problems] for o in self.optimizers]
        return stats.friedmanchisquare(*cols)

    def wilcoxon(self, reference: str, alpha: float = 0.05) -> list[dict]:
        """Rank-sum test of ``reference`` against every other optimizer, Holm-corrected per problem.

        ``verdict`` is '+' if the reference is significantly better, '-' if worse, '=' otherwise.
        """
        if reference not in self.optimizers:
            raise KeyError(reference)
        rows = []
        for prob in self.problems:
            ref = self.values(reference, prob)
            others = [o for o in self.optimizers if o != reference]
            raw = []
            for o in others:
                v = self.values(o, prob)
                raw.append(1.0 if np.allclose(ref, v) else stats.ranksums(ref, v).pvalue)
            adj = holm(raw) if raw else []
            for o, pr, pa in zip(others, raw, adj):
                v = self.values(o, prob)
                better = np.median(ref) < np.median(v)
                verdict = "=" if pa >= alpha else ("+" if better else "-")
                rows.append({"problem": prob, "reference": reference, "other": o,
                             "p_raw": pr, "p_holm": pa, "verdict": verdict})
        return rows

    def score(self, reference: str, alpha: float = 0.05) -> dict[str, str]:
        """Win/tie/loss count of ``reference`` against each other optimizer, e.g. {'de': '8/3/1'}."""
        out = {}
        rows = self.wilcoxon(reference, alpha)
        for o in self.optimizers:
            if o == reference:
                continue
            v = [r["verdict"] for r in rows if r["other"] == o]
            out[o] = f"{v.count('+')}/{v.count('=')}/{v.count('-')}"
        return out

    def to_csv(self, path: str) -> None:
        """One row per run."""
        import csv

        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["problem", "optimizer", "seed", "fun", "error", "nfev", "time_s"])
            for r in self.results:
                w.writerow([r.problem, r.optimizer, r.seed, r.fun, r.error, r.nfev, r.time_s])

    # ---------- plots ----------
    def plot_convergence(self, problem: str | None = None, ax=None, log: bool = True):
        """Median best-so-far curve with interquartile band for each optimizer."""
        import matplotlib.pyplot as plt

        problem = problem or self.problems[0]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        for opt in self.optimizers:
            runs = [r for r in self.results if r.optimizer == opt and r.problem == problem]
            H = np.full((len(runs), self.budget), np.nan)
            for i, r in enumerate(runs):
                h = r.history - (0 if r.error is None else r.fun - r.error)
                H[i, : h.size] = h
                H[i, h.size:] = h[-1]
            med = np.nanmedian(H, axis=0)
            q1, q3 = np.nanpercentile(H, [25, 75], axis=0)
            x = np.arange(1, self.budget + 1)
            ax.plot(x, med, label=opt, lw=1.5)
            ax.fill_between(x, q1, q3, alpha=0.15)
        if log:
            ax.set_yscale("symlog", linthresh=1e-8)
        ax.set_xlabel("function evaluations")
        ax.set_ylabel("error  f - f*")
        ax.set_title(problem)
        ax.legend(fontsize=8)
        return ax

    def plot_box(self, problem: str | None = None, ax=None, log: bool = True):
        """Box plot of final errors over runs."""
        import matplotlib.pyplot as plt

        problem = problem or self.problems[0]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        ax.boxplot([self.values(o, problem) for o in self.optimizers])
        ax.set_xticks(range(1, len(self.optimizers) + 1), self.optimizers, rotation=45, ha="right")
        if log:
            ax.set_yscale("symlog", linthresh=1e-8)
        ax.set_ylabel("final error")
        ax.set_title(problem)
        return ax

    def report(self, reference: str | None = None) -> str:
        """Plain-text report: mean error table, average ranks and, optionally, win/tie/loss."""
        lines = [f"Budget {self.budget} evaluations, {self.runs} runs per pair\n"]
        w = max(len(p) for p in self.problems) + 2
        cw = max(10, max(len(o) for o in self.optimizers) + 2)
        lines.append("mean f - f*".ljust(w) + "".join(o.rjust(cw) for o in self.optimizers))
        rows = self.summary()
        for p in self.problems:
            vals = {r["optimizer"]: r["mean"] for r in rows if r["problem"] == p}
            best = min(vals.values())
            cells = []
            for o in self.optimizers:
                s = f"{vals[o]:.2e}" + ("*" if vals[o] == best else " ")
                cells.append(s.rjust(cw))
            lines.append(p.ljust(w) + "".join(cells))
        lines.append("\n(* = best mean on that problem)\n\nAverage rank (1 = best):")
        for o, r in self.ranks().items():
            lines.append(f"  {o:<18}{r:.2f}")
        if reference:
            lines.append(f"\n{reference} vs others, win/tie/loss (rank-sum + Holm, alpha 0.05):")
            for o, s in self.score(reference).items():
                lines.append(f"  {o:<18}{s}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.report()


def compare(
    optimizers: Iterable,
    problems,
    budget: int = 10_000,
    runs: int = 25,
    dim: int = 10,
    shift: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> Benchmark:
    """Run every optimizer on every problem ``runs`` times under the same budget and seeds.

    Parameters
    ----------
    optimizers : list
        Names (``"de"``), callables, or ``(name, callable)`` tuples.
    problems : str, Problem or list
        Names of built-in functions (built with ``dim`` and ``shift``) or Problem objects.
    budget : int
        Function evaluations per run, identical for every method.
    runs : int
        Independent runs. Run ``r`` uses seed ``seed + r`` for every optimizer.
    """
    opts = _resolve_optimizers(optimizers)
    probs = _resolve_problems(problems, dim, shift)
    results = []
    for prob in probs:
        for name, fn in opts:
            for r in range(runs):
                res = fn(prob, budget=budget, seed=seed + r)
                res.optimizer = name
                results.append(res)
            if verbose:
                v = [x.error if x.error is not None else x.fun for x in results[-runs:]]
                print(f"  {prob.name:<28}{name:<18}median {np.median(v):.3e}")
    return Benchmark(results, budget, runs, [n for n, _ in opts], [p.name for p in probs])
