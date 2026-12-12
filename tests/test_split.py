import numpy as np

from hmrec.config import DataConfig
from hmrec.data.split import make_splits

from hmrec.data.split import COLD, LONG_TAIL, WARM, WEEK, item_group
from hmrec.data.store import load_split, save_split


def test_target_week_follows_training_window(splits):
    test = splits["test"]
    assert test.train_start + 12 * WEEK == test.target_start
    assert splits["val"].target_start + WEEK == test.target_start


def test_no_training_row_falls_in_target_week(splits):
    for split in splits.values():
        assert (split.train["t_dat"] < split.target_start).all()


def test_cold_items_have_no_training_purchases(splits):
    items = splits["test"].items
    assert (items.loc[items["group"] == COLD, "train_count"] == 0).all()
    assert (items.loc[items["group"] != COLD, "train_count"] > 0).all()


def test_synthetic_test_week_contains_cold_items(splits):
    test = splits["test"]
    groups = test.items["group"].to_numpy()[test.target["item"]]
    assert (groups == COLD).any()


def test_item_group_thresholds():
    import pandas as pd
    groups = item_group(pd.Series([0, 1, 3, 4]), long_tail_max=3)
    assert list(groups) == [COLD, LONG_TAIL, LONG_TAIL, WARM]


def test_indices_are_dense(splits):
    s = splits["test"]
    assert s.train["user"].between(0, s.n_users - 1).all()
    assert s.target["item"].between(0, s.n_items - 1).all()
    assert not s.target.duplicated().any()


def test_save_and_load_roundtrip(splits, tmp_path):
    save_split(splits["val"], tmp_path)
    loaded = load_split(tmp_path, "val")
    assert loaded.n_items == splits["val"].n_items
    assert np.array_equal(loaded.train["item"], splits["val"].train["item"])


def _modes(synthetic, mode, catalog=None):
    import dataclasses
    tx, _ = synthetic
    cfg = DataConfig(train_weeks=12, min_user_purchases=3, max_users=200, long_tail_max=3, seed=3)
    return make_splits(tx, dataclasses.replace(cfg, candidates=mode), catalog=catalog)["test"]


def test_observed_cold_candidates_are_all_bought_by_evaluated_users(synthetic):
    split = _modes(synthetic, "observed")
    cold = set(np.flatnonzero(split.items["group"].to_numpy() == COLD))
    assert cold <= set(split.target["item"])


def test_active_candidates_include_items_sold_to_customers_outside_the_sample(synthetic):
    observed, active = _modes(synthetic, "observed"), _modes(synthetic, "active")
    assert set(observed.items["article_id"]) < set(active.items["article_id"])
    assert active.name == "test_active"


def test_catalog_candidates_are_the_whole_catalog(synthetic):
    tx, _ = synthetic
    catalog = np.arange(tx["article_id"].max() + 50)
    split = _modes(synthetic, "catalog", catalog=catalog)
    assert np.array_equal(np.sort(split.items["article_id"]), catalog)
    assert split.name == "test_catalog"


def test_candidate_mode_keeps_training_data_identical(synthetic):
    observed, active = _modes(synthetic, "observed"), _modes(synthetic, "active")
    ids = lambda s: s.items["article_id"].to_numpy()[s.train["item"]]
    assert np.array_equal(ids(observed), ids(active))
    assert len(observed.target) == len(active.target)
