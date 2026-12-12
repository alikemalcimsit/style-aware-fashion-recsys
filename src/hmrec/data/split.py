"""Time-based train/target splits.

A split has a training window of `train_weeks` weeks and the one week that follows it
(the target week). Two splits are built from the same data:

* ``val``  – target = second-to-last week, used to tune models (e.g. epochs);
* ``test`` – target = last week, used for the reported numbers.

Item groups are defined by the number of purchases in the training window:
cold (0), long-tail (1..long_tail_max) and warm (more).

The candidate set (the items a model may recommend) is set by ``DataConfig.candidates``:

* ``observed`` – items sold in training + items the *evaluated* customers buy in the
  target week. Every cold candidate is then a correct answer, which flatters cold-start
  methods; kept only to reproduce the intermediate report.
* ``active``   – items sold in training + items sold to *any* customer in the target
  week (an approximation of the assortment on sale that week).
* ``catalog``  – every article in the catalog (strict lower bound for cold-start).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hmrec.config import DataConfig

WEEK = pd.Timedelta(days=7)
COLD, LONG_TAIL, WARM = "cold", "long_tail", "warm"
CANDIDATE_MODES = ("observed", "active", "catalog")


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


def candidate_articles(all_tx: pd.DataFrame, train_raw: pd.DataFrame, target_raw: pd.DataFrame,
                       target_start: pd.Timestamp, mode: str,
                       catalog: np.ndarray | None) -> np.ndarray:
    sold_in_train = train_raw["article_id"].unique()
    if mode == "observed":
        return np.union1d(sold_in_train, target_raw["article_id"].unique())
    if mode == "active":
        in_week = all_tx[(all_tx["t_dat"] >= target_start) & (all_tx["t_dat"] < target_start + WEEK)]
        return np.union1d(sold_in_train, in_week["article_id"].unique())
    if mode == "catalog":
        if catalog is None:
            raise ValueError("candidates='catalog' needs the list of catalog article ids")
        return np.union1d(sold_in_train, catalog)
    raise ValueError(f"unknown candidate mode {mode!r}; expected one of {CANDIDATE_MODES}")


def make_split(tx: pd.DataFrame, customers: pd.Index, target_start: pd.Timestamp,
               cfg: DataConfig, name: str, catalog: np.ndarray | None = None) -> Split:
    train_start = target_start - cfg.train_weeks * WEEK
    all_tx = tx
    tx = tx[tx["customer_id"].isin(customers)]
    train_raw = tx[(tx["t_dat"] >= train_start) & (tx["t_dat"] < target_start)]
    target_raw = tx[(tx["t_dat"] >= target_start) & (tx["t_dat"] < target_start + WEEK)]

    user_counts = train_raw.groupby("customer_id").size()
    kept_users = user_counts[user_counts >= cfg.min_user_purchases].index
    train_raw = train_raw[train_raw["customer_id"].isin(kept_users)]
    target_raw = target_raw[target_raw["customer_id"].isin(kept_users)]

    article_ids = candidate_articles(all_tx, train_raw, target_raw, target_start,
                                     cfg.candidates, catalog)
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
    full_name = name if cfg.candidates == "observed" else f"{name}_{cfg.candidates}"
    return Split(full_name, train, target, items, users, train_start, target_start)


def make_splits(tx: pd.DataFrame, cfg: DataConfig,
                catalog: np.ndarray | None = None) -> dict[str, Split]:
    last_day = tx["t_dat"].max().normalize()
    test_start = last_day - WEEK + pd.Timedelta(days=1)
    val_start = test_start - WEEK
    customers = sample_customers(tx, cfg)
    return {
        "val": make_split(tx, customers, val_start, cfg, "val", catalog),
        "test": make_split(tx, customers, test_start, cfg, "test", catalog),
    }
