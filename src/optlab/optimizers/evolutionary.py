"""Evolutionary methods: GA, DE, JADE, L-SHADE, CMA-ES and the (1+1)-ES."""

from __future__ import annotations

import numpy as np

from ..core import Objective, reflect, uniform


def ga(obj: Objective, rng: np.random.Generator, pop_size: int = 50, crossover_rate: float = 0.9,
       eta_c: float = 15.0, eta_m: float = 20.0, tournament: int = 2, elite: int = 2) -> None:
    """Real-coded GA: tournament selection, SBX crossover, polynomial mutation, elitism.

    Deb and Agrawal (1995), "Simulated binary crossover for continuous search space".
    """
    p = obj.problem
    lo, hi = p.lower, p.upper
    d = p.dim
    pm = 1.0 / d
    X = uniform(rng, p, pop_size)
    F = obj.batch(X)

    def pick():
        idx = rng.integers(pop_size, size=tournament)
        return X[idx[np.argmin(F[idx])]]

    while True:
        order = np.argsort(F)
        children = [X[i].copy() for i in order[:elite]]
        child_f = [F[i] for i in order[:elite]]
        while len(children) < pop_size:
            a, b = pick().copy(), pick().copy()
            if rng.random() < crossover_rate:
                u = rng.random(d)
                beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                                (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                a, b = 0.5 * ((1 + beta) * a + (1 - beta) * b), 0.5 * ((1 - beta) * a + (1 + beta) * b)
            for c in (a, b):
                mask = rng.random(d) < pm
                u = rng.random(d)
                delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                                 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                c = np.clip(c + mask * delta * (hi - lo), lo, hi)
                if len(children) < pop_size:
                    children.append(c)
                    child_f.append(obj(c))
        X, F = np.array(children), np.array(child_f)


def de(obj: Objective, rng: np.random.Generator, pop_size: int = 30, F: float = 0.5,
       CR: float = 0.9, strategy: str = "rand1") -> None:
    """Differential evolution, DE/rand/1/bin or DE/best/1/bin.

    Storn and Price (1997), J. Global Optim. 11, 341-359.
    """
    p = obj.problem
    d = p.dim
    X = uniform(rng, p, pop_size)
    fit = obj.batch(X)
    while True:
        for i in range(pop_size):
            r = rng.choice([j for j in range(pop_size) if j != i], 3, replace=False)
            base = X[np.argmin(fit)] if strategy == "best1" else X[r[0]]
            v = base + F * (X[r[1]] - X[r[2]])
            jr = rng.integers(d)
            mask = rng.random(d) < CR
            mask[jr] = True
            u = reflect(np.where(mask, v, X[i]), p.lower, p.upper)
            fu = obj(u)
            if fu <= fit[i]:
                X[i], fit[i] = u, fu


def _lehmer(values, weights):
    w = weights / weights.sum()
    return np.sum(w * values**2) / max(np.sum(w * values), 1e-12)


def jade(obj: Objective, rng: np.random.Generator, pop_size: int = 30, p_best: float = 0.1,
         c: float = 0.1) -> None:
    """JADE: DE/current-to-pbest/1 with optional archive and adaptive F and CR.

    Zhang and Sanderson (2009), IEEE Trans. Evol. Comput. 13(5), 945-958.
    """
    p = obj.problem
    d = p.dim
    X = uniform(rng, p, pop_size)
    fit = obj.batch(X)
    archive: list[np.ndarray] = []
    muF, muCR = 0.5, 0.5
    while True:
        SF, SCR, dF = [], [], []
        order = np.argsort(fit)
        n_best = max(2, int(round(p_best * pop_size)))
        pool = np.vstack([X] + archive) if archive else X.copy()
        for i in range(pop_size):
            CRi = float(np.clip(rng.normal(muCR, 0.1), 0, 1))
            Fi = 0.0
            while Fi <= 0:
                Fi = muF + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            Fi = min(Fi, 1.0)
            xp = X[order[rng.integers(n_best)]]
            r1 = (i + 1 + rng.integers(pop_size - 1)) % pop_size
            r2 = rng.integers(len(pool))
            while r2 == i or r2 == r1:
                r2 = rng.integers(len(pool))
            v = X[i] + Fi * (xp - X[i]) + Fi * (X[r1] - pool[r2])
            mask = rng.random(d) < CRi
            mask[rng.integers(d)] = True
            u = reflect(np.where(mask, v, X[i]), p.lower, p.upper)
            fu = obj(u)
            if fu < fit[i]:
                archive.append(X[i].copy())
                SF.append(Fi); SCR.append(CRi); dF.append(fit[i] - fu)
                X[i], fit[i] = u, fu
            elif fu == fit[i]:
                X[i] = u
        while len(archive) > pop_size:
            archive.pop(rng.integers(len(archive)))
        if SF:
            muCR = (1 - c) * muCR + c * float(np.mean(SCR))
            muF = (1 - c) * muF + c * _lehmer(np.array(SF), np.ones(len(SF)))


def lshade(obj: Objective, rng: np.random.Generator, pop_init_factor: float = 18.0,
           pop_min: int = 4, memory_size: int = 6, p_best: float = 0.11, arc_rate: float = 2.6) -> None:
    """L-SHADE: success-history adaptive DE with linear population size reduction.

    Tanabe and Fukunaga (2014), "Improving the search performance of SHADE using linear
    population size reduction", IEEE CEC, 1658-1665.
    """
    p = obj.problem
    d = p.dim
    N_init = max(pop_min + 1, int(round(pop_init_factor * d)))
    N_init = min(N_init, max(pop_min + 1, obj.budget // 10))
    N = N_init
    X = uniform(rng, p, N)
    fit = obj.batch(X)
    MF, MCR = np.full(memory_size, 0.5), np.full(memory_size, 0.5)
    k = 0
    archive: list[np.ndarray] = []
    while True:
        SF, SCR, dF = [], [], []
        order = np.argsort(fit)
        n_best = max(2, int(round(p_best * N)))
        newX, newfit = X.copy(), fit.copy()
        pool = np.vstack([X] + archive) if archive else X
        for i in range(N):
            ri = rng.integers(memory_size)
            CRi = 0.0 if MCR[ri] < 0 else float(np.clip(rng.normal(MCR[ri], 0.1), 0, 1))
            Fi = 0.0
            while Fi <= 0:
                Fi = MF[ri] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            Fi = min(Fi, 1.0)
            xp = X[order[rng.integers(n_best)]]
            r1 = (i + 1 + rng.integers(N - 1)) % N
            r2 = rng.integers(len(pool))
            while r2 == i or r2 == r1:
                r2 = rng.integers(len(pool))
            v = X[i] + Fi * (xp - X[i]) + Fi * (X[r1] - pool[r2])
            v = np.where(v < p.lower, (p.lower + X[i]) / 2, v)
            v = np.where(v > p.upper, (p.upper + X[i]) / 2, v)
            mask = rng.random(d) < CRi
            mask[rng.integers(d)] = True
            u = np.where(mask, v, X[i])
            fu = obj(u)
            if fu <= fit[i]:
                newX[i], newfit[i] = u, fu
                if fu < fit[i]:
                    archive.append(X[i].copy())
                    SF.append(Fi); SCR.append(CRi); dF.append(fit[i] - fu)
        X, fit = newX, newfit
        arc_max = int(round(arc_rate * N))
        while len(archive) > arc_max:
            archive.pop(rng.integers(len(archive)))
        if SF:
            w = np.array(dF)
            MF[k] = _lehmer(np.array(SF), w)
            MCR[k] = -1.0 if MCR[k] < 0 or max(SCR) == 0 else _lehmer(np.array(SCR), w)
            k = (k + 1) % memory_size
        N_next = int(round((pop_min - N_init) / obj.budget * obj.nfev + N_init))
        N_next = max(pop_min, N_next)
        if N_next < N:
            keep = np.argsort(fit)[:N_next]
            X, fit, N = X[keep], fit[keep], N_next


def cmaes(obj: Objective, rng: np.random.Generator, sigma0: float = 0.3,
          pop_size: int | None = None) -> None:
    """CMA-ES with rank-mu and rank-one updates (standard default parameters).

    Hansen (2016), "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772.
    ``sigma0`` is a fraction of the box width. Restarts from a new random mean on stagnation.
    """
    p = obj.problem
    n = p.dim
    width = p.upper - p.lower
    lam = pop_size or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w**2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

    while True:  # restart loop
        # work in normalized coordinates z in [0, 1]^n
        m = rng.random(n)
        sigma = sigma0
        pc, ps = np.zeros(n), np.zeros(n)
        B, D, C = np.eye(n), np.ones(n), np.eye(n)
        eig_counter = 0
        best_gen = []
        gen = 0
        while True:
            Z = rng.standard_normal((lam, n))
            Y = Z @ (B * D).T
            Xn = m + sigma * Y
            Xn_c = np.clip(Xn, 0, 1)
            pen = np.sum((Xn - Xn_c) ** 2, axis=1)
            f = np.array([obj(p.lower + x * width) for x in Xn_c])
            finite = f[np.isfinite(f)]
            scale = np.median(np.abs(finite)) + 1e-12 if finite.size else 1.0
            fpen = f + scale * pen  # rank out-of-box samples behind their clipped value
            idx = np.argsort(fpen)
            m_old = m
            m = w @ Xn[idx[:mu]]
            y_w = (m - m_old) / sigma
            C_inv_sqrt = B @ np.diag(1 / D) @ B.T
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (C_inv_sqrt @ y_w)
            hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chiN < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
            Yk = (Xn[idx[:mu]] - m_old) / sigma
            C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                 + cmu * (Yk.T * w) @ Yk)
            sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            sigma = min(sigma, 1.0)
            eig_counter += lam
            if eig_counter > lam / (c1 + cmu) / n / 10:
                eig_counter = 0
                C = np.triu(C) + np.triu(C, 1).T
                ev, B = np.linalg.eigh(C)
                D = np.sqrt(np.maximum(ev, 1e-20))
            gen += 1
            best_gen.append(f[idx[0]])
            stalled = gen > 10 + 30 * n / lam and (
                np.ptp(best_gen[-int(10 + 30 * n / lam):]) < 1e-12 * (abs(best_gen[-1]) + 1e-12)
            )
            if sigma * D.max() < 1e-12 or D.max() / D.min() > 1e7 or stalled:
                break


def one_plus_one_es(obj: Objective, rng: np.random.Generator, sigma0: float = 0.2,
                    restart_sigma: float = 1e-9) -> None:
    """(1+1)-ES with the 1/5th success rule, restarting when the step size collapses.

    Rechenberg (1973); success-rule form after Kern et al. (2004), Natural Computing 3, 77-112.
    """
    p = obj.problem
    width = p.upper - p.lower
    while True:
        x = p.lower + rng.random(p.dim) * width
        fx = obj(x)
        sigma = sigma0
        while sigma > restart_sigma:
            y = reflect(x + sigma * width * rng.standard_normal(p.dim), p.lower, p.upper)
            fy = obj(y)
            if fy <= fx:
                x, fx = y, fy
                sigma *= np.exp(1 / 3)
            else:
                sigma *= np.exp(-1 / 12)
