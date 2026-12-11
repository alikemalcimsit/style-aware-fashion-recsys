"""Train and evaluate all models; write results/metrics.json and results/results.md.

Protocol: neural models are tuned with early stopping on the `val` split; they are then
retrained on the `test` split's training window for the selected number of epochs and
evaluated on the last week. Baselines have no training epochs and are fitted directly.
"""
import argparse
import dataclasses
import json
import logging
import time

import numpy as np
import pandas as pd

from hmrec.config import PROCESSED_DIR, RESULTS_DIR, TrainConfig
from hmrec.data.store import load_split
from hmrec.eval.evaluate import evaluate
from hmrec.eval.report import results_table
from hmrec.features.clip_features import features_for_items
from hmrec.models.baselines import ContentKNN, ItemKNN, Popularity
from hmrec.models.trainer import LightGCNRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
VAL_USERS = 20_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+",
                   default=["pop", "itemknn", "clipknn", "lightgcn", "mm-both"],
                   help="pop itemknn clipknn[-image|-text] lightgcn mm-image mm-text mm-both mm-both-nodrop")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--eval-users", type=int, default=None, help="subsample test users")
    p.add_argument("--tag", default="main")
    return p.parse_args()


def neural(kind: str | None, cfg: TrainConfig, name: str, val, test, clip) -> tuple:
    """Tune on val (early stopping), retrain on test window with the chosen epochs."""
    feats = lambda split: None if kind is None else features_for_items(
        clip, split.items["article_id"].to_numpy(), kind)
    validate = lambda m: evaluate(m, val, ks=(12,), max_users=VAL_USERS)["overall"]["NDCG@12"]
    tuned = LightGCNRecommender(cfg, feats(val), name=name).fit(val, validate=validate)
    epochs = tuned.best_epoch or cfg.epochs
    logging.info("%s: best epoch on val = %s", name, epochs)
    final = LightGCNRecommender(cfg, feats(test), name=name).fit(test, epochs=epochs)
    return final, {"best_epoch": epochs, "val_history": tuned.history}


def build(key: str, cfg: TrainConfig, val, test, clip):
    if key == "pop":
        return Popularity().fit(test), {}
    if key == "itemknn":
        return ItemKNN().fit(test), {}
    if key.startswith("clipknn"):
        kind = key.split("-")[1] if "-" in key else "both"
        feats = features_for_items(clip, test.items["article_id"].to_numpy(), kind)
        model = ContentKNN(feats)
        model.name = f"CLIP-KNN ({kind})"
        return model.fit(test), {}
    if key == "lightgcn":
        return neural(None, cfg, "LightGCN", val, test, clip)
    if key.startswith("mm-"):
        kind = key.split("-")[1]
        no_drop = key.endswith("nodrop")
        run_cfg = dataclasses.replace(cfg, cold_dropout=0.0) if no_drop else cfg
        name = f"MM-LightGCN ({kind}{', no dropout' if no_drop else ''})"
        return neural(kind, run_cfg, name, val, test, clip)
    raise ValueError(f"unknown model key {key!r}")


def save_embeddings(model: LightGCNRecommender, key: str) -> None:
    """Final user/item vectors for the demo app (test split order)."""
    out = RESULTS_DIR / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{key}.npz", users=model.user_vecs, items=model.item_vecs)


def main() -> None:
    args = parse_args()
    cfg = dataclasses.replace(TrainConfig(), epochs=args.epochs)
    val, test = load_split(PROCESSED_DIR, "val"), load_split(PROCESSED_DIR, "test")
    needs_clip = any(k.startswith(("clipknn", "mm-")) for k in args.models)
    clip = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet") if needs_clip else None

    results = []
    for key in args.models:
        started = time.time()
        model, extra = build(key, cfg, val, test, clip)
        result = evaluate(model, test, max_users=args.eval_users)
        result.update(extra, key=key, fit_eval_seconds=round(time.time() - started, 1))
        logging.info("%s -> %s", model.name, result["overall"])
        results.append(result)
        if isinstance(model, LightGCNRecommender):
            save_embeddings(model, key)

    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {"config": dataclasses.asdict(cfg), "results": results}
    (RESULTS_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(payload, indent=2, default=float))
    (RESULTS_DIR / f"results_{args.tag}.md").write_text(results_table(results))
    print(results_table(results))


if __name__ == "__main__":
    np.seterr(divide="ignore", invalid="ignore")
    main()
