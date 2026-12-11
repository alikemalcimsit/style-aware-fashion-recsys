"""Small synthetic H&M-like data for tests and smoke runs (no download needed).

Every item belongs to a hidden "style"; every customer prefers one style. Items are
launched over time, so the last weeks contain new (cold) items, as in real fashion data.
"""
import numpy as np
import pandas as pd

COLOURS = ["Black", "White", "Blue", "Red", "Green", "Beige", "Pink", "Grey"]
TYPES = ["Dress", "Trousers", "Sweater", "T-shirt", "Jacket", "Skirt", "Shirt", "Top"]


def make_synthetic(n_users: int = 400, n_items: int = 300, n_styles: int = 8,
                   n_weeks: int = 15, buys_per_user: int = 14,
                   seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    item_style = rng.integers(0, n_styles, n_items)
    launch_week = rng.integers(0, n_weeks, n_items)
    appeal = rng.lognormal(0.0, 1.0, n_items)
    user_style = rng.integers(0, n_styles, n_users)
    start = pd.Timestamp("2020-06-01")

    rows = []
    for u in range(n_users):
        for _ in range(rng.poisson(buys_per_user) + 1):
            week = rng.integers(0, n_weeks)
            available = np.flatnonzero(launch_week <= week)
            weight = appeal[available] * np.where(item_style[available] == user_style[u], 8.0, 1.0)
            item = rng.choice(available, p=weight / weight.sum())
            day = start + pd.Timedelta(days=int(week * 7 + rng.integers(0, 7)))
            rows.append((day, f"c{u:05d}", 100_000 + item))

    tx = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id"])
    tx = tx.assign(customer_id=tx["customer_id"].astype("string"),
                   price=np.float32(0.03), sales_channel_id=np.int8(2))
    articles = pd.DataFrame({
        "article_id": 100_000 + np.arange(n_items),
        "prod_name": [f"Item {i}" for i in range(n_items)],
        "product_type_name": [TYPES[s] for s in item_style],
        "product_group_name": "Garment Upper body",
        "colour_group_name": [COLOURS[s] for s in item_style],
        "graphical_appearance_name": "Solid",
        "detail_desc": [f"A {COLOURS[s].lower()} {TYPES[s].lower()} in style {s}."
                        for s in item_style],
        "style": item_style,
    })
    return tx.sort_values("t_dat", ignore_index=True), articles
