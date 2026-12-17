"""Product groups of the recommendations vs. what customers buy next week.

    python scripts/category_share.py catalog
Uses the saved test embeddings (results/checkpoints/<model>_<setting>.npz) and a fixed
sample of evaluated customers; writes results/category_share_<setting>.json.
"""
import json
import sys

import numpy as np
import pandas as pd

from hmrec.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR
from hmrec.data.io import load_articles
from hmrec.data.store import load_split

K = 12
SAMPLE = 3000
SEED = 0
MODELS = ("lightgcn", "mm-both")


def shares(groups: np.ndarray) -> dict[str, float]:
    return {str(k): float(v) for k, v in pd.Series(groups).value_counts(normalize=True).items()}


def main(setting: str) -> None:
    split = load_split(PROCESSED_DIR, f"test_{setting}")
    articles = load_articles(RAW_DIR).set_index("article_id")
    group = articles.loc[split.items["article_id"], "product_group_name"].to_numpy()
    users = np.random.default_rng(SEED).choice(split.target["user"].unique(), SAMPLE, replace=False)
    result = {"bought_next_week": shares(group[split.target[split.target["user"].isin(users)]["item"]]),
              "history": shares(group[split.train[split.train["user"].isin(users)]["item"]])}
    for name in MODELS:
        ckpt = np.load(RESULTS_DIR / "checkpoints" / f"{name}_{setting}.npz")
        scores = ckpt["users"][users] @ ckpt["items"].T
        top = np.argpartition(-scores, K - 1, axis=1)[:, :K]
        result[name] = shares(group[top.ravel()])
    path = RESULTS_DIR / f"category_share_{setting}.json"
    path.write_text(json.dumps(result, indent=2))
    table = pd.DataFrame(result).fillna(0).mul(100).round(1)
    print(table.sort_values("bought_next_week", ascending=False).head(10))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "catalog")
