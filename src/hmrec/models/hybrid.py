"""Slot hybrid: a collaborative model fills the list, a content model fills a few slots
reserved for cold (never sold) items.

ID-based models cannot rank cold items at all, while content models can but are weak on
the rest. Instead of mixing scores on different scales, the hybrid keeps both rankings and
reserves `cold_slots` positions at the end of the first `list_k` results for the best
cold items of the content model. With `cold_slots=0` it is exactly the main model
restricted to non-cold items.
"""
import numpy as np

from hmrec.models.base import Recommender


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


class SlotHybrid(Recommender):
    def __init__(self, main: Recommender, cold_model: Recommender, is_cold: np.ndarray,
                 cold_slots: int, list_k: int = 12, name: str | None = None):
        if not 0 <= cold_slots <= list_k:
            raise ValueError(f"cold_slots must be in [0, {list_k}], got {cold_slots}")
        self.main, self.cold_model = main, cold_model
        self.is_cold = np.asarray(is_cold, dtype=bool)
        self.cold_slots, self.list_k = cold_slots, list_k
        self.name = name or f"Hybrid ({cold_slots} cold slots)"

    def fit(self, split) -> "SlotHybrid":
        self.main.fit(split)
        self.cold_model.fit(split)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError("the hybrid merges two rankings; use recommend()")

    def recommend(self, users: np.ndarray, k: int, batch_size: int = 2048) -> np.ndarray:
        slots = min(self.cold_slots, k)
        lead = min(self.list_k, k) - slots
        out = []
        for start in range(0, len(users), batch_size):
            batch = users[start:start + batch_size]
            main = np.where(self.is_cold, -np.inf, self.main.score(batch))
            warm_ranked = _top(main, k - slots)
            if slots == 0:
                out.append(warm_ranked)
                continue
            cold = np.where(self.is_cold, self.cold_model.score(batch), -np.inf)
            cold_ranked = _top(cold, slots)
            out.append(np.hstack([warm_ranked[:, :lead], cold_ranked, warm_ranked[:, lead:]]))
        return np.vstack(out)


def pick_cold_slots(curve: list[dict], max_loss: float) -> int:
    """Most cold slots whose overall NDCG@12 is within `max_loss` (relative) of 0 slots.

    Overall accuracy alone always prefers 0 slots, because cold items are only a few
    percent of purchases; the rule fixes in advance how much overall accuracy is traded
    for cold-start recall. `curve` holds {"slots", "NDCG@12"} entries, one with slots=0.
    """
    base = next(c["NDCG@12"] for c in curve if c["slots"] == 0)
    return max(c["slots"] for c in curve if c["NDCG@12"] >= (1 - max_loss) * base)
