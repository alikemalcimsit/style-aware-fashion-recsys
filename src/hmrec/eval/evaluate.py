"""Evaluate a recommender on a split: overall metrics and per item group (warm/long-tail/cold)."""
import numpy as np

from hmrec.data.split import COLD, LONG_TAIL, WARM, Split
from hmrec.eval.metrics import (coverage_at_k, ndcg_at_k, ndcg_per_user, precision_at_k,
                                recall_at_k, recall_per_user)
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


def _per_user(ranked: np.ndarray, relevant: list[set[int]], users: np.ndarray, k: int) -> dict:
    return {"users": users, f"R@{k}": recall_per_user(ranked, relevant, k),
            f"NDCG@{k}": ndcg_per_user(ranked, relevant, k)}


def evaluate(model: Recommender, split: Split, ks: tuple[int, ...] = (12, 20),
             max_users: int | None = None, seed: int = 0, per_user: bool = False) -> dict:
    """Metrics overall and per item group.

    With per_user=True the result also has "per_user": {group: {users, R@k, NDCG@k}} at
    the first k, for significance tests (see hmrec.eval.significance).
    """
    users, relevant = target_sets(split)
    if max_users is not None and len(users) > max_users:
        keep = np.sort(np.random.default_rng(seed).choice(len(users), max_users, replace=False))
        users, relevant = users[keep], [relevant[i] for i in keep]
    ranked = model.recommend(users, k=max(ks))
    row_of = {u: r for r, u in enumerate(users)}

    result = {"model": model.name, "overall": _metrics(ranked, relevant, ks, True)}
    result["overall"].update({f"Coverage@{k}": coverage_at_k(ranked, split.n_items, k) for k in ks})
    if per_user:
        result["per_user"] = {"overall": _per_user(ranked, relevant, users, ks[0])}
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
        if per_user:
            result["per_user"][group] = _per_user(ranked[idx], [s for _, s in rows], users[idx], ks[0])
    recommended_groups = item_group[ranked[:, :ks[0]]]
    result["rec_share"] = {g: float((recommended_groups == g).mean()) for g in GROUPS}
    return result
