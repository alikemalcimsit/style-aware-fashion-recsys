"""Evaluate a recommender on a split: overall metrics and per item group (warm/long-tail/cold)."""
import numpy as np

from hmrec.data.split import COLD, LONG_TAIL, WARM, Split
from hmrec.eval.metrics import coverage_at_k, ndcg_at_k, precision_at_k, recall_at_k
from hmrec.models.base import Recommender

GROUPS = (WARM, LONG_TAIL, COLD)


def target_sets(split: Split) -> tuple[np.ndarray, list[set[int]]]:
    """Users who buy in the target week and the set of items each of them buys."""
    grouped = split.target.groupby("user")["item"].apply(set)
    return grouped.index.to_numpy(), list(grouped.to_numpy())


def _metrics(ranked: np.ndarray, relevant: list[set[int]], ks: tuple[int, ...],
             with_precision: bool) -> dict[str, float]:
    out = {"users": len(relevant)}
    for k in ks:
        if with_precision:
            out[f"P@{k}"] = precision_at_k(ranked, relevant, k)
        out[f"R@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"NDCG@{k}"] = ndcg_at_k(ranked, relevant, k)
    return out


def evaluate(model: Recommender, split: Split, ks: tuple[int, ...] = (12, 20),
             max_users: int | None = None, seed: int = 0) -> dict:
    users, relevant = target_sets(split)
    if max_users is not None and len(users) > max_users:
        keep = np.sort(np.random.default_rng(seed).choice(len(users), max_users, replace=False))
        users, relevant = users[keep], [relevant[i] for i in keep]
    ranked = model.recommend(users, k=max(ks))
    row_of = {u: r for r, u in enumerate(users)}

    result = {"model": model.name, "overall": _metrics(ranked, relevant, ks, True)}
    result["overall"].update({f"Coverage@{k}": coverage_at_k(ranked, split.n_items, k) for k in ks})
    item_group = split.items["group"].to_numpy()
    for group in GROUPS:
        rows = [(row_of[u], {i for i in rel if item_group[i] == group})
                for u, rel in zip(users, relevant)]
        rows = [(r, s) for r, s in rows if s]
        if not rows:
            result[group] = {"users": 0}
            continue
        idx = np.array([r for r, _ in rows])
        result[group] = _metrics(ranked[idx], [s for _, s in rows], ks, False)
    recommended_groups = item_group[ranked[:, :ks[0]]]
    result["rec_share"] = {g: float((recommended_groups == g).mean()) for g in GROUPS}
    return result
