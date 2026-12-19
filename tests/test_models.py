import numpy as np

from hmrec.config import TrainConfig
from hmrec.eval.evaluate import evaluate
from hmrec.models.baselines import ContentKNN, ItemKNN, Popularity, top_k_sparse
from hmrec.models.trainer import LightGCNRecommender

FAST = TrainConfig(embedding_dim=16, num_layers=2, lr=1e-2, batch_size=1024, epochs=25,
                   cold_dropout=0.3)


def style_features(synthetic, split):
    """One-hot style as a stand-in for CLIP features."""
    _, articles = synthetic
    style = articles.set_index("article_id").loc[split.items["article_id"], "style"].to_numpy()
    return np.eye(style.max() + 1, dtype=np.float32)[style]


def test_top_k_sparse_keeps_largest():
    m = top_k_sparse(np.array([[0.1, 0.9, 0.5]]), 2).toarray()
    assert list(m[0]) == [0.0, 0.9, 0.5]


def test_recommend_returns_sorted_top_k(splits):
    model = Popularity().fit(splits["test"])
    recs = model.recommend(np.arange(5), k=10)
    assert recs.shape == (5, 10)
    pop = model.popularity
    assert (np.diff(pop[recs[0]]) <= 0).all()


def test_popularity_never_recommends_cold_items(splits):
    result = evaluate(Popularity().fit(splits["test"]), splits["test"])
    assert result["rec_share"]["cold"] == 0.0


def test_itemknn_beats_random_ranking(splits):
    result = evaluate(ItemKNN(neighbours=50).fit(splits["test"]), splits["test"])
    random_recall = 12 / splits["test"].n_items
    assert result["overall"]["R@12"] > random_recall


def test_content_knn_reaches_cold_items(synthetic, splits):
    split = splits["test"]
    result = evaluate(ContentKNN(style_features(synthetic, split)).fit(split), split)
    assert result["cold"]["R@20"] > 0


def test_lightgcn_trains_and_loss_decreases(splits):
    model = LightGCNRecommender(FAST).fit(splits["test"], epochs=8)
    losses = [h["loss"] for h in model.history]
    assert losses[-1] < losses[0]


def test_multimodal_lightgcn_helps_cold_items(synthetic, splits):
    split = splits["test"]
    plain = evaluate(LightGCNRecommender(FAST).fit(split), split)
    mm = evaluate(LightGCNRecommender(FAST, style_features(synthetic, split)).fit(split), split)
    assert mm["cold"]["R@20"] > plain["cold"]["R@20"]


def _tiny_split(splits, rows):
    """The synthetic test split with its training window replaced by `rows`."""
    import dataclasses
    import pandas as pd
    base = splits["test"]
    train = pd.DataFrame(rows, columns=["user", "item", "t_dat"])
    return dataclasses.replace(base, train=train)


def test_repurchase_ranks_own_recent_purchase_first(splits):
    from hmrec.models.baselines import RepurchasePopular
    start = splits["test"].target_start
    day = lambda n: start - pd_days(n)
    split = _tiny_split(splits, [(0, 5, day(2)), (0, 6, day(40)), (1, 7, day(1)), (2, 7, day(1))])
    recs = RepurchasePopular(half_life_days=7).fit(split).recommend(np.array([0]), k=3)[0]
    assert list(recs[:2]) == [5, 6]          # own purchases, recent one first
    assert recs[2] == 7                      # then last week's best-seller


def test_repurchase_falls_back_to_popularity_for_new_user(splits):
    from hmrec.models.baselines import RepurchasePopular
    start = splits["test"].target_start
    split = _tiny_split(splits, [(1, 7, start - pd_days(1)), (2, 7, start - pd_days(1)),
                                 (2, 8, start - pd_days(2))])
    recs = RepurchasePopular().fit(split).recommend(np.array([0]), k=2)[0]
    assert list(recs) == [7, 8]


def pd_days(n):
    import pandas as pd
    return pd.Timedelta(days=n)
