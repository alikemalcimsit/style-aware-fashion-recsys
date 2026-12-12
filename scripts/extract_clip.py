"""Extract CLIP image/text features for the articles of our splits (or --all).

Incremental: articles already in clip_features.parquet are kept, only new ones are encoded.
"""
import argparse
import logging

import numpy as np
import pandas as pd

from hmrec.config import IMAGE_DIR, PROCESSED_DIR, RAW_DIR
from hmrec.data.io import load_articles
from hmrec.data.store import load_split
from hmrec.features.clip_features import build_features
from hmrec.models.trainer import pick_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


OUT = PROCESSED_DIR / "clip_features.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="every article in the catalog")
    articles = load_articles(RAW_DIR)
    if not parser.parse_args().all:
        needed = np.union1d(load_split(PROCESSED_DIR, "val").items["article_id"],
                            load_split(PROCESSED_DIR, "test").items["article_id"])
        articles = articles[articles["article_id"].isin(needed)]
    existing = pd.read_parquet(OUT) if OUT.exists() else None
    if existing is not None:
        articles = articles[~articles["article_id"].isin(existing["article_id"])]
    articles = articles.reset_index(drop=True)
    logging.info("extracting CLIP features for %d new articles", len(articles))
    if articles.empty:
        return
    features = build_features(articles, IMAGE_DIR, pick_device())
    if existing is not None:
        features = pd.concat([existing, features], ignore_index=True)
    features.to_parquet(OUT, index=False)


if __name__ == "__main__":
    main()
