import numpy as np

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
