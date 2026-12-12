import numpy as np
import pytest

from hmrec.models.base import Recommender
from hmrec.models.hybrid import SlotHybrid


class Fixed(Recommender):
    """Returns a fixed score row for every user."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def fit(self, split):
        return self

    def score(self, users):
        return np.tile(self.scores, (len(users), 1))


# items 0..9; items 7, 8, 9 are cold
IS_COLD = np.array([False] * 7 + [True] * 3)
MAIN = Fixed([9, 8, 7, 6, 5, 4, 3, 100, 99, 98])   # would rank the cold items first
COLD = Fixed([0, 0, 0, 0, 0, 0, 0, 1, 3, 2])        # prefers cold item 8, then 9


def test_without_cold_slots_cold_items_are_never_recommended():
    hybrid = SlotHybrid(MAIN, COLD, IS_COLD, cold_slots=0, list_k=4)
    ranked = hybrid.recommend(np.array([0, 1]), k=6)
    assert ranked[0].tolist() == [0, 1, 2, 3, 4, 5]


def test_cold_slots_fill_the_end_of_the_main_list():
    hybrid = SlotHybrid(MAIN, COLD, IS_COLD, cold_slots=2, list_k=4)
    ranked = hybrid.recommend(np.array([0]), k=6)
    assert ranked[0].tolist() == [0, 1, 8, 9, 2, 3]


def test_recommendations_are_unique_and_of_length_k():
    hybrid = SlotHybrid(MAIN, COLD, IS_COLD, cold_slots=3, list_k=5)
    ranked = hybrid.recommend(np.arange(3), k=7)
    assert ranked.shape == (3, 7)
    assert all(len(set(row)) == 7 for row in ranked)


def test_rejects_more_cold_slots_than_the_list_holds():
    with pytest.raises(ValueError):
        SlotHybrid(MAIN, COLD, IS_COLD, cold_slots=5, list_k=4)


def test_pick_cold_slots_takes_the_most_slots_within_the_allowed_loss():
    from hmrec.models.hybrid import pick_cold_slots
    curve = [{"slots": 0, "NDCG@12": 1.00}, {"slots": 1, "NDCG@12": 0.99},
             {"slots": 2, "NDCG@12": 0.985}, {"slots": 3, "NDCG@12": 0.95}]
    assert pick_cold_slots(curve, max_loss=0.02) == 2
    assert pick_cold_slots(curve, max_loss=0.0) == 0
