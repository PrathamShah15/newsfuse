import itertools

import numpy as np

from newsfuse import select

SCORES = np.array([1.0, 0.95, 0.5, 0.1])
SIM = np.array([[1, 0.95, 0.1, 0], [0.95, 1, 0.1, 0], [0.1, 0.1, 1, 0], [0, 0, 0, 1.0]])


def test_greedy_repeats_and_mmr_does_not():
    assert select.greedy(SCORES, [10] * 4, 20) == [0, 1]
    assert select.mmr(SCORES, SIM, [10] * 4, 20, trade_off=0.6) == [0, 2]


def test_near_copies_are_never_taken():
    assert select.mmr(SCORES, SIM, [10] * 4, 40, trade_off=1.0) == [0, 2, 3]


def test_budget_and_no_duplicates():
    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(1, 25))
        x = rng.random((n, 6))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        words = rng.integers(3, 40, n)
        groups = rng.integers(0, 4, n)
        for chosen in (
            select.mmr(rng.random(n), x @ x.T, words, 50),
            select.submodular(x @ x.T, words, 50, groups),
        ):
            assert len(set(chosen)) == len(chosen) > 0
            assert sum(words[chosen]) <= 50


def test_single_sentence_longer_than_budget_is_still_returned():
    assert select.mmr(np.array([1.0, 2.0]), np.eye(2), [90, 80], 50) == [1]
    assert select.submodular(np.eye(2), [90, 80], 50, np.array([0, 1])) != []
    assert select.mmr(np.zeros(0), np.zeros((0, 0)), [], 50) == []


def test_submodular_greedy_is_close_to_the_best_subset():
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.random((8, 5))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sim, groups = x @ x.T, rng.integers(0, 3, 8)

        def value(s, sim=sim, groups=groups):
            cover = np.minimum(sim[:, list(s)].sum(axis=1), 0.2 * sim.sum(axis=1)).sum()
            r = sim.mean(axis=1)
            return cover + 5 * sum(np.sqrt(sum(r[i] for i in s if groups[i] == g)) for g in range(3))

        best = max(value(s) for s in itertools.combinations(range(8), 3))
        assert value(select.submodular(sim, [1] * 8, 3, groups)) >= (1 - 1 / np.e) * best


def test_reading_order():
    assert select.reading_order([5, 0, 3], [0, 0, 0, 1, 1, 2], [0, 1, 2, 0, 1, 0]) == [0, 3, 5]
