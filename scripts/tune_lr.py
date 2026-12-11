"""Short learning-rate sweep for (MM-)LightGCN on the validation split."""
import argparse
import dataclasses
import json
import logging

import pandas as pd

from hmrec.config import PROCESSED_DIR, RESULTS_DIR, TrainConfig
from hmrec.data.store import load_split
from hmrec.eval.evaluate import evaluate
from hmrec.features.clip_features import features_for_items
from hmrec.models.trainer import LightGCNRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lrs", nargs="+", type=float, default=[5e-3, 2e-2])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--kind", default=None, help="content kind for MM model (None = ID only)")
    args = p.parse_args()
    val = load_split(PROCESSED_DIR, "val")
    feats = None
    if args.kind:
        clip = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet")
        feats = features_for_items(clip, val.items["article_id"].to_numpy(), args.kind)
    validate = lambda m: evaluate(m, val, ks=(12,), max_users=20_000)["overall"]["NDCG@12"]
    out = {}
    for lr in args.lrs:
        cfg = dataclasses.replace(TrainConfig(), lr=lr, epochs=args.epochs, patience=99)
        model = LightGCNRecommender(cfg, feats).fit(val, validate=validate)
        out[str(lr)] = [h.get("val") for h in model.history if "val" in h]
        logging.info("lr=%s val NDCG@12 per check: %s", lr, out[str(lr)])
    (RESULTS_DIR / f"lr_sweep_{args.kind or 'id'}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
