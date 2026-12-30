import numpy as np

from newsfuse.baselines import lead, oracle
from newsfuse.evaluate import Result, bootstrap_difference, evaluate, markdown, repetition
from tests.test_data import CLUSTER


def test_repetition():
    assert repetition(["Flood hits Kochi city"]) == 0
    assert repetition(["Flood hits Kochi", "Flood hits Kochi"]) == 50
    assert repetition([]) == 0


def test_parallel_run_equals_serial_run():
    clusters = [CLUSTER] * 20
    a, b = (evaluate("lead", lead, clusters, 20, workers=w) for w in (1, 2))
    assert np.array_equal(a.rouge, b.rouge)
    assert "| lead |" in markdown([a.row()])


def test_bootstrap_interval():
    rng = np.random.default_rng(0)
    base = rng.normal(5, 2, (400, 3))
    a, b = Result("a", base + 1, 0, 0, 0), Result("b", base, 0, 0, 0)
    mean, low, high = bootstrap_difference(a, b)
    assert np.allclose([mean, low, high], 1)
    noisy = Result("c", rng.normal(5, 2, (400, 3)), 0, 0, 0)
    _, low, high = bootstrap_difference(noisy, b)
    assert low < 0 < high


def test_oracle_is_best():
    o, base = (evaluate(f.__name__, f, [CLUSTER], 25) for f in (oracle, lead))
    assert o.rouge[0, 1] >= base.rouge[0, 1]
