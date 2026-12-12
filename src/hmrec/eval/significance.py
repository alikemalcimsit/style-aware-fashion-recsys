"""Bootstrap confidence intervals over evaluated customers.

Every model is evaluated on the same customers, so two models are compared with a
*paired* bootstrap: customers are resampled and the mean per-customer difference is
recomputed, which removes the variance that comes from which customers are easy.
"""
import numpy as np

N_RESAMPLES = 1000
ALPHA = 0.05


def _resample_means(values: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_ci(values: np.ndarray, n: int = N_RESAMPLES, seed: int = 0) -> tuple[float, float, float]:
    """Mean and its (1 - ALPHA) percentile interval."""
    values = np.asarray(values, dtype=float)
    means = _resample_means(values, n, seed)
    low, high = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = N_RESAMPLES,
                     seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of a - b, its interval, and a two-sided bootstrap p-value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs per-customer values for the same customers")
    diff = a - b
    means = _resample_means(diff, n, seed)
    low, high = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    if not diff.any():
        return 0.0, 0.0, 0.0, 1.0
    share_below = (means <= 0).mean() if diff.mean() > 0 else (means >= 0).mean()
    p = min(1.0, 2 * share_below)
    return float(diff.mean()), float(low), float(high), float(p)
