"""Exploratory data analysis: summary numbers and figures for the report."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hmrec.data.split import COLD, Split  # noqa: E402


def dataset_summary(tx: pd.DataFrame, articles: pd.DataFrame, customers: pd.DataFrame) -> dict:
    per_user = tx.groupby("customer_id").size()
    per_item = tx.groupby("article_id").size()
    return {
        "transactions": int(len(tx)),
        "customers_with_purchase": int(per_user.size),
        "customers_total": int(len(customers)),
        "articles_total": int(len(articles)),
        "articles_sold": int(per_item.size),
        "first_day": str(tx["t_dat"].min().date()),
        "last_day": str(tx["t_dat"].max().date()),
        "median_purchases_per_user": float(per_user.median()),
        "median_sales_per_item": float(per_item.median()),
        "top1pct_items_share_of_sales": float(
            per_item.sort_values(ascending=False).head(max(1, len(per_item) // 100)).sum()
            / per_item.sum()),
        "online_share": float((tx["sales_channel_id"] == 2).mean()),
    }


BURN_IN_WEEKS = 8  # at the start of the log every article looks "new"


def weekly_new_item_share(tx: pd.DataFrame) -> pd.Series:
    """Per full week: share of sold articles that had never been sold before that week."""
    week = tx["t_dat"].dt.to_period("W").dt.start_time
    first_week = tx.assign(week=week).groupby("article_id")["week"].min()
    sold = tx.assign(week=week)[["week", "article_id"]].drop_duplicates()
    is_new = sold["article_id"].map(first_week) == sold["week"]
    # drop the burn-in weeks and the last, partial week
    return is_new.groupby(sold["week"]).mean().iloc[BURN_IN_WEEKS:-1]


def repeat_purchase_rate(split: Split) -> float:
    """Share of target-week purchases of items the user already bought in training."""
    seen = set(zip(split.train["user"], split.train["item"]))
    return float(np.mean([(u, i) in seen for u, i in zip(split.target["user"], split.target["item"])]))


def split_summary(split: Split) -> dict:
    groups = split.items["group"].to_numpy()[split.target["item"].to_numpy()]
    return {
        "train_start": str(split.train_start.date()),
        "target_start": str(split.target_start.date()),
        "users": split.n_users, "items": split.n_items,
        "train_interactions": int(len(split.train)),
        "unique_train_pairs": int(len(split.train[["user", "item"]].drop_duplicates())),
        "target_users": int(split.target["user"].nunique()),
        "target_pairs": int(len(split.target)),
        "target_share_by_group": pd.Series(groups).value_counts(normalize=True).round(4).to_dict(),
        "cold_items_in_target": int((split.items["group"] == COLD).sum()),
        "repeat_purchase_rate": repeat_purchase_rate(split),
        "density": float(len(split.train[["user", "item"]].drop_duplicates())
                         / (split.n_users * split.n_items)),
    }


def plot_long_tail(tx: pd.DataFrame, out: Path) -> None:
    per_item = np.sort(tx.groupby("article_id").size().to_numpy())[::-1]
    per_user = tx.groupby("customer_id").size().to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    axes[0].loglog(np.arange(1, len(per_item) + 1), per_item)
    axes[0].set(xlabel="Article rank", ylabel="Purchases", title="(a) Item popularity")
    axes[1].hist(np.clip(per_user, 1, 100), bins=50, log=True)
    axes[1].set(xlabel="Purchases per customer (clipped at 100)", ylabel="Customers",
                title="(b) Customer activity")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_new_items(share: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(share.index, share.to_numpy() * 100)
    ax.set(ylabel="% new articles", title="Articles sold for the first time")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_product_groups(tx: pd.DataFrame, articles: pd.DataFrame, out: Path) -> None:
    group = tx["article_id"].map(articles.set_index("article_id")["product_group_name"])
    top = group.value_counts(normalize=True).head(8)[::-1] * 100
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.barh(top.index, top.to_numpy())
    ax.set(xlabel="% of purchases", title="Purchases by product group")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
