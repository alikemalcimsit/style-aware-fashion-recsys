import numpy as np

from hmrec.eval.significance import bootstrap_ci, paired_bootstrap


def test_confidence_interval_contains_the_mean():
    values = np.random.default_rng(0).random(500)
    mean, low, high = bootstrap_ci(values, seed=1)
    assert low < mean < high
    assert mean == values.mean()


def test_identical_models_have_zero_difference():
    values = np.random.default_rng(0).random(300)
    diff, low, high, p = paired_bootstrap(values, values, seed=1)
    assert diff == 0 and low == 0 and high == 0
    assert p == 1.0


def test_clearly_better_model_is_significant():
    rng = np.random.default_rng(0)
    base = rng.random(1000)
    better = base + 0.1 + rng.normal(0, 0.01, 1000)
    diff, low, high, p = paired_bootstrap(better, base, seed=1)
    assert low > 0 and p < 0.01
