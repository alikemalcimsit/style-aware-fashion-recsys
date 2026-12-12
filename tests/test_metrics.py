import numpy as np
import pytest

from hmrec.eval.metrics import coverage_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_perfect_ranking_scores_one():
    ranked = np.array([[3, 1, 2]])
    relevant = [{3}]
    assert precision_at_k(ranked, relevant, 1) == 1.0
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx(1.0)


def test_hit_at_second_position_is_discounted():
    ranked = np.array([[0, 5, 6]])
    assert ndcg_at_k(ranked, [{5}], 3) == pytest.approx(1 / np.log2(3))


def test_recall_and_precision_average_over_users():
    ranked = np.array([[1, 2], [3, 4]])
    relevant = [{1, 9}, {7}]
    assert precision_at_k(ranked, relevant, 2) == pytest.approx((1 / 2 + 0) / 2)
    assert recall_at_k(ranked, relevant, 2) == pytest.approx((1 / 2 + 0) / 2)


def test_ndcg_ideal_uses_min_of_relevant_and_k():
    ranked = np.array([[1, 2]])
    assert ndcg_at_k(ranked, [{1, 2, 3, 4}], 2) == pytest.approx(1.0)


def test_coverage_counts_distinct_items():
    ranked = np.array([[0, 1], [1, 2]])
    assert coverage_at_k(ranked, n_items=10, k=2) == pytest.approx(0.3)


def test_per_user_values_average_to_the_reported_metric():
    from hmrec.eval.metrics import ndcg_at_k, ndcg_per_user, recall_at_k, recall_per_user
    ranked = np.array([[1, 2, 3], [4, 5, 6]])
    relevant = [{2}, {7, 4}]
    assert recall_per_user(ranked, relevant, 3).tolist() == [1.0, 0.5]
    assert recall_at_k(ranked, relevant, 3) == 0.75
    assert ndcg_per_user(ranked, relevant, 3).mean() == ndcg_at_k(ranked, relevant, 3)
