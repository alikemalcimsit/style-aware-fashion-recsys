"""Time-based train/target splits.

A split has a training window of `train_weeks` weeks and the one week that follows it
(the target week). Two splits are built from the same data:

* ``val``  – target = second-to-last week, used to tune models (e.g. epochs);
* ``test`` – target = last week, used for the reported numbers.

Item groups are defined by the number of purchases in the training window:
cold (0), long-tail (1..long_tail_max) and warm (more).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hmrec.config import DataConfig

WEEK = pd.Timedelta(days=7)
COLD, LONG_TAIL, WARM = "cold", "long_tail", "warm"


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame      # columns: user, item, t_dat   (integer indices)
    target: pd.DataFrame     # columns: user, item          (unique pairs)
    items: pd.DataFrame      # index = item idx; article_id, train_count, group
    users: pd.DataFrame      # index = user idx; customer_id
    train_start: pd.Timestamp
    target_start: pd.Timestamp

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)


def sample_customers(tx: pd.DataFrame, cfg: DataConfig) -> pd.Index:
    """Customers active enough in the recent past, optionally sub-sampled for speed."""
    last_day = tx["t_dat"].max()
    recent = tx[tx["t_dat"] > last_day - (cfg.train_weeks + 1) * WEEK]
    counts = recent.groupby("customer_id").size()
    eligible = counts[counts >= cfg.min_user_purchases].index
    if cfg.max_users is None or len(eligible) <= cfg.max_users:
        return pd.Index(eligible)
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(len(eligible), size=cfg.max_users, replace=False)
    return pd.Index(eligible[np.sort(chosen)])


def item_group(train_count: pd.Series, long_tail_max: int) -> pd.Series:
    return pd.Series(
        np.select([train_count == 0, train_count <= long_tail_max], [COLD, LONG_TAIL], WARM),
        index=train_count.index,
    )


def make_split(tx: pd.DataFrame, customers: pd.Index, target_start: pd.Timestamp,
               cfg: DataConfig, name: str) -> Split:
    train_start = target_start - cfg.train_weeks * WEEK
    tx = tx[tx["customer_id"].isin(customers)]
    train_raw = tx[(tx["t_dat"] >= train_start) & (tx["t_dat"] < target_start)]
    target_raw = tx[(tx["t_dat"] >= target_start) & (tx["t_dat"] < target_start + WEEK)]

    user_counts = train_raw.groupby("customer_id").size()
    kept_users = user_counts[user_counts >= cfg.min_user_purchases].index
    train_raw = train_raw[train_raw["customer_id"].isin(kept_users)]
    target_raw = target_raw[target_raw["customer_id"].isin(kept_users)]

    # Candidate items: everything sold in training + every item sold in the target week
    # (new arrivals are known to the retailer before they sell).
    article_ids = np.union1d(train_raw["article_id"].unique(), target_raw["article_id"].unique())
    item_index = pd.Index(article_ids, name="article_id")
    user_index = pd.Index(np.sort(kept_users.to_numpy()), name="customer_id")

    train = pd.DataFrame({
        "user": user_index.get_indexer(train_raw["customer_id"]),
        "item": item_index.get_indexer(train_raw["article_id"]),
        "t_dat": train_raw["t_dat"].to_numpy(),
    })
    target = pd.DataFrame({
        "user": user_index.get_indexer(target_raw["customer_id"]),
        "item": item_index.get_indexer(target_raw["article_id"]),
    }).drop_duplicates(ignore_index=True)

    train_count = (train.groupby("item").size()
                   .reindex(range(len(item_index)), fill_value=0))
    items = pd.DataFrame({
        "article_id": item_index.to_numpy(),
        "train_count": train_count.to_numpy(),
        "group": item_group(train_count, cfg.long_tail_max).to_numpy(),
    })
    users = pd.DataFrame({"customer_id": user_index.to_numpy()})
    return Split(name, train, target, items, users, train_start, target_start)


def make_splits(tx: pd.DataFrame, cfg: DataConfig) -> dict[str, Split]:
    last_day = tx["t_dat"].max().normalize()
    test_start = last_day - WEEK + pd.Timedelta(days=1)
    val_start = test_start - WEEK
    customers = sample_customers(tx, cfg)
    return {
        "val": make_split(tx, customers, val_start, cfg, "val"),
        "test": make_split(tx, customers, test_start, cfg, "test"),
    }
