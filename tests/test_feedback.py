import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from feedback import rank, reason, rocchio_update  # noqa: E402

ITEMS = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])


def test_like_moves_user_towards_item_without_mutating_input():
    user = np.array([0.1, 0.0])
    updated = rocchio_update(user, ITEMS, liked=[1], disliked=[])
    assert updated[1] > 0 and user[1] == 0.0


def test_dislike_pushes_item_down_the_ranking():
    user = np.array([1.0, 0.9])
    before = rank(user, ITEMS, 3)
    after = rank(rocchio_update(user, ITEMS, liked=[], disliked=[0]), ITEMS, 3)
    assert after.index(0) > before.index(0)


def test_rank_excludes_items():
    assert 0 not in rank(np.array([1.0, 0.0]), ITEMS, 2, exclude={0})


def test_reason_prefers_visual_neighbour():
    clip = np.array([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
    text = reason(1, history=[0], clip=clip, group="warm", describe=lambda i: f"item {i}")
    assert text == "Daha önce aldığın item 0 ürününe benziyor"
    assert reason(2, [0], clip, "cold", str) == "Tarzına uyan yeni ürün"


def test_reason_says_when_the_item_was_bought_before_and_uses_the_fallback():
    clip = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert reason(0, [0], clip, "warm", str) == "Daha önce aldın, yeniden alabilirsin"
    assert reason(1, [0], clip, "warm", str, fallback="Geçen haftanın çok satanı") \
        == "Geçen haftanın çok satanı"


def test_hybrid_rank_reserves_the_last_slots_for_cold_items():
    from feedback import hybrid_rank
    item_vecs = np.array([[1.0, 0], [0.9, 0], [0.8, 0], [5.0, 0], [4.0, 0]])
    clip = np.array([[1.0, 0], [1.0, 0], [1.0, 0], [0.0, 1], [0.6, 0.8]])
    is_cold = np.array([False, False, False, True, True])
    ranked = hybrid_rank(np.array([1.0, 0]), item_vecs, np.array([0.0, 1]), clip, is_cold,
                         k=3, cold_slots=1)
    assert ranked == [0, 1, 3]


def test_hybrid_rank_without_slots_never_shows_cold_items_and_respects_exclude():
    from feedback import hybrid_rank
    item_vecs = np.array([[1.0, 0], [0.9, 0], [0.8, 0], [5.0, 0]])
    clip = np.eye(4, 2)
    is_cold = np.array([False, False, False, True])
    ranked = hybrid_rank(np.array([1.0, 0]), item_vecs, np.array([1.0, 0]), clip, is_cold,
                         k=2, cold_slots=0, exclude={0})
    assert ranked == [1, 2]


def test_slot_merge_takes_main_scores_and_fills_last_slots_with_cold_items():
    from feedback import slot_merge
    main_scores = np.array([3.0, 2.0, 1.0, 9.0, 0.5])
    clip = np.array([[1.0, 0], [1.0, 0], [1.0, 0], [0.0, 1], [0.6, 0.8]])
    is_cold = np.array([False, False, False, True, True])
    ranked = slot_merge(main_scores, np.array([0.0, 1]), clip, is_cold, k=3, cold_slots=1,
                        exclude={0})
    assert ranked == [1, 2, 3]
    assert main_scores[0] == 3.0        # input is not modified
