import numpy as np
import pytest

import optlab

ALL = optlab.list_optimizers()


@pytest.mark.parametrize("name", ALL)
def test_budget_is_never_exceeded(name):
    p = optlab.get_problem("rastrigin", dim=5)
    r = optlab.minimize(p, method=name, budget=777, seed=3)
    assert r.nfev <= 777
    assert r.history.size == r.nfev
    assert np.all(np.diff(r.history) <= 0)  # best-so-far never gets worse


@pytest.mark.parametrize("name", ALL)
def test_solution_inside_bounds(name):
    p = optlab.get_problem("ackley", dim=4)
    r = optlab.minimize(p, method=name, budget=1000, seed=0)
    assert np.all(r.x >= p.lower) and np.all(r.x <= p.upper)
    assert np.isclose(p(r.x), r.fun)


@pytest.mark.parametrize("name", ALL)
def test_same_seed_same_result(name):
    p = optlab.get_problem("sphere", dim=3)
    a = optlab.minimize(p, method=name, budget=600, seed=42)
    b = optlab.minimize(p, method=name, budget=600, seed=42)
    assert a.fun == b.fun


@pytest.mark.parametrize("name", [n for n in ALL if n not in ("random_search", "gwo")])
def test_beats_random_search_on_sphere(name):
    p = optlab.get_problem("sphere", dim=5)
    rs = optlab.minimize(p, method="random_search", budget=3000, seed=1).fun
    r = optlab.minimize(p, method=name, budget=3000, seed=1).fun
    assert r < rs


@pytest.mark.parametrize("name", optlab.list_problems())
def test_known_optimum(name):
    from optlab.problems.functions import FUNCTIONS

    func, lo, hi, fstar, xstar, _ = FUNCTIONS[name]
    assert abs(func(np.full(6, xstar)) - fstar) < 1e-4


def test_shift_moves_optimum_and_is_reproducible():
    a = optlab.get_problem("sphere", 5, shift=True, seed=1)
    b = optlab.get_problem("sphere", 5, shift=True, seed=1)
    assert a(np.zeros(5)) > 0
    x = np.linspace(-50, 50, 5)
    assert a(x) == b(x)


def test_plain_function_and_bounds():
    r = optlab.minimize(lambda x: (x[0] - 1) ** 2 + (x[1] + 2) ** 2, [(-5, 5), (-5, 5)],
                        method="cmaes", budget=2000, seed=0)
    assert np.allclose(r.x, [1, -2], atol=1e-3)
    assert r.error is None


def test_register_custom_optimizer():
    @optlab.register("my_rs_test")
    def my_rs(obj, rng):
        while True:
            obj(obj.problem.lower + rng.random(obj.problem.dim) * (obj.problem.upper - obj.problem.lower))

    r = optlab.minimize(optlab.get_problem("sphere", 3), method="my_rs_test", budget=100, seed=0)
    assert r.nfev == 100


def test_compare_and_statistics():
    b = optlab.compare(["random_search", "de", "cmaes"], ["sphere", "rastrigin"],
                       budget=1500, runs=5, dim=3, verbose=False)
    assert len(b.results) == 3 * 2 * 5
    ranks = b.ranks()
    assert list(ranks)[-1] == "random_search"
    rows = b.wilcoxon("cmaes")
    assert {r["verdict"] for r in rows} <= {"+", "-", "="}
    assert "Average rank" in b.report(reference="de")


def test_holm():
    adj = optlab.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
