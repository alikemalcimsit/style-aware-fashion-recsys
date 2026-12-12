"""Top-K ranking metrics for implicit feedback.

`ranked` is a (n_users, K) array of item indices, best first.
`relevant` is a list of item-index sets, one per row of `ranked`.
"""
import numpy as np


def _hits(ranked: np.ndarray, relevant: list[set[int]]) -> np.ndarray:
    return np.array([[item in rel for item in row] for row, rel in zip(ranked, relevant)],
                    dtype=bool)


def recall_per_user(ranked: np.ndarray, relevant: list[set[int]], k: int) -> np.ndarray:
    hits = _hits(ranked[:, :k], relevant)
    sizes = np.array([len(r) for r in relevant], dtype=float)
    return hits.sum(axis=1) / sizes


def ndcg_per_user(ranked: np.ndarray, relevant: list[set[int]], k: int) -> np.ndarray:
    hits = _hits(ranked[:, :k], relevant)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts).sum(axis=1)
    ideal_len = np.minimum([len(r) for r in relevant], k)
    idcg = np.array([discounts[:n].sum() for n in ideal_len])
    return dcg / idcg


def precision_at_k(ranked: np.ndarray, relevant: list[set[int]], k: int) -> float:
    hits = _hits(ranked[:, :k], relevant)
    return float(hits.sum(axis=1).mean() / k)


def recall_at_k(ranked: np.ndarray, relevant: list[set[int]], k: int) -> float:
    return float(recall_per_user(ranked, relevant, k).mean())


def ndcg_at_k(ranked: np.ndarray, relevant: list[set[int]], k: int) -> float:
    return float(ndcg_per_user(ranked, relevant, k).mean())


def coverage_at_k(ranked: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalog that appears in at least one top-K list."""
    return float(len(np.unique(ranked[:, :k])) / n_items)
