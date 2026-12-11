"""Extract CLIP image/text features for every article that appears in a split."""
import logging

import numpy as np
import pandas as pd

from hmrec.config import IMAGE_DIR, PROCESSED_DIR, RAW_DIR
from hmrec.data.io import load_articles
from hmrec.data.store import load_split
from hmrec.features.clip_features import build_features
from hmrec.models.trainer import pick_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    needed = np.union1d(load_split(PROCESSED_DIR, "val").items["article_id"],
                        load_split(PROCESSED_DIR, "test").items["article_id"])
    articles = load_articles(RAW_DIR)
    articles = articles[articles["article_id"].isin(needed)].reset_index(drop=True)
    logging.info("extracting CLIP features for %d articles", len(articles))
    features = build_features(articles, IMAGE_DIR, pick_device())
    features.to_parquet(PROCESSED_DIR / "clip_features.parquet", index=False)


if __name__ == "__main__":
    main()
