"""Train and evaluate all models; write results/metrics.json and results/results.md.

Protocol: neural models are tuned with early stopping on the `val` split; they are then
retrained on the `test` split's training window for the selected number of epochs and
evaluated on the last week. Baselines have no training epochs and are fitted directly.
The hybrid's number of cold slots is chosen the same way, on the validation split.

    python scripts/run_experiments.py --candidates active --tag active
"""
import argparse
import dataclasses
import json
import logging
import time

import numpy as np
import pandas as pd

from hmrec.config import PROCESSED_DIR, RESULTS_DIR, TrainConfig
from hmrec.data.split import CANDIDATE_MODES, COLD
from hmrec.data.store import load_split
from hmrec.eval.evaluate import evaluate
from hmrec.eval.report import results_table
from hmrec.features.clip_features import features_for_items
from hmrec.models.baselines import ContentKNN, ItemKNN, Popularity, RepurchasePopular
from hmrec.models.hybrid import SlotHybrid, pick_cold_slots
from hmrec.models.trainer import LightGCNRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
VAL_USERS = 20_000
HYBRID_SLOTS = (0, 1, 2, 3, 4, 6)   # cold slots in the top-12 tried on validation
HYBRID_MAX_LOSS = 0.02              # accept at most 2% relative loss of overall NDCG@12
HALF_LIVES = (3, 7, 14, 30)         # repurchase decay half-lives (days) tried on validation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+",
                   default=["pop", "itemknn", "clipknn", "lightgcn", "mm-both"],
                   help="pop itemknn clipknn[-image|-text] lightgcn mm-image mm-text mm-both "
                        "mm-both-nodrop hybrid repurchase hybrid-rep")
    p.add_argument("--candidates", choices=CANDIDATE_MODES, default="observed",
                   help="which candidate set the splits use (see hmrec.data.split)")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--eval-users", type=int, default=None, help="subsample test users")
    p.add_argument("--tag", default="main")
    p.add_argument("--seed", type=int, default=TrainConfig.seed, help="training seed (repeat runs)")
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
    return final, {"best_epoch": epochs, "val_history": tuned.history}, tuned


def clip_knn(kind: str, split, clip) -> ContentKNN:
    model = ContentKNN(features_for_items(clip, split.items["article_id"].to_numpy(), kind))
    model.name = f"CLIP-KNN ({kind})"
    return model.fit(split)


def hybrid_curve(main, cold_model, split, max_users: int | None) -> list[dict]:
    """Overall NDCG@12 and cold recall for every number of cold slots."""
    is_cold = split.items["group"].to_numpy() == COLD
    curve = []
    for slots in HYBRID_SLOTS:
        result = evaluate(SlotHybrid(main, cold_model, is_cold, slots), split, ks=(12,),
                          max_users=max_users)
        curve.append({"slots": slots, "NDCG@12": result["overall"]["NDCG@12"],
                      "cold_R@12": result[COLD].get("R@12", 0.0)})
        logging.info("hybrid %s", curve[-1])
    return curve


def hybrid(cfg: TrainConfig, val, test, clip, lightgcn) -> tuple:
    """LightGCN for the list, CLIP-KNN for reserved cold slots; slots chosen on val."""
    final, extra, tuned = lightgcn
    val_curve = hybrid_curve(tuned, clip_knn("both", val, clip), val, VAL_USERS)
    best = pick_cold_slots(val_curve, HYBRID_MAX_LOSS)
    test_cold = clip_knn("both", test, clip)
    test_curve = hybrid_curve(final, test_cold, test, None)
    is_cold = test.items["group"].to_numpy() == COLD
    model = SlotHybrid(final, test_cold, is_cold, best,
                       name=f"Hybrid (LightGCN + CLIP, {best} cold slots)")
    return model, {"cold_slots": best, "val_curve": val_curve, "test_curve": test_curve,
                   "best_epoch": extra["best_epoch"]}


def repurchase(val, test) -> tuple:
    """Repurchase + popular, with the decay half-life chosen on val."""
    scores = {hl: evaluate(RepurchasePopular(hl).fit(val), val, ks=(12,),
                           max_users=VAL_USERS)["overall"]["NDCG@12"] for hl in HALF_LIVES}
    best = max(scores, key=scores.get)
    logging.info("repurchase half-life on val: %s -> %s", scores, best)
    return (RepurchasePopular(best).fit(test), RepurchasePopular(best).fit(val),
            {"half_life_days": best, "val_scores": scores})


def hybrid_rep(val, test, clip, rep) -> tuple:
    """Repurchase + popular for the list, CLIP-KNN for reserved cold slots; slots chosen on val."""
    final, tuned, extra = rep
    val_curve = hybrid_curve(tuned, clip_knn("both", val, clip), val, VAL_USERS)
    best = pick_cold_slots(val_curve, HYBRID_MAX_LOSS)
    test_cold = clip_knn("both", test, clip)
    test_curve = hybrid_curve(final, test_cold, test, None)
    is_cold = test.items["group"].to_numpy() == COLD
    model = SlotHybrid(final, test_cold, is_cold, best,
                       name=f"Hybrid (Repurchase + CLIP, {best} cold slots)")
    return model, {"cold_slots": best, "val_curve": val_curve, "test_curve": test_curve,
                   "half_life_days": extra["half_life_days"]}


def build(key: str, cfg: TrainConfig, val, test, clip, cache: dict):
    """Return (model, extra info). `cache` keeps trained LightGCN runs for the hybrid."""
    if key == "pop":
        return Popularity().fit(test), {}
    if key == "itemknn":
        return ItemKNN().fit(test), {}
    if key.startswith("clipknn"):
        return clip_knn(key.split("-")[1] if "-" in key else "both", test, clip), {}
    if key in ("lightgcn", "hybrid"):
        if "lightgcn" not in cache:
            cache["lightgcn"] = neural(None, cfg, "LightGCN", val, test, clip)
        if key == "hybrid":
            return hybrid(cfg, val, test, clip, cache["lightgcn"])
        return cache["lightgcn"][:2]
    if key in ("repurchase", "hybrid-rep"):
        if "repurchase" not in cache:
            cache["repurchase"] = repurchase(val, test)
        if key == "hybrid-rep":
            return hybrid_rep(val, test, clip, cache["repurchase"])
        final, _, extra = cache["repurchase"]
        return final, extra
    if key.startswith("mm-"):
        kind = key.split("-")[1]
        no_drop = key.endswith("nodrop")
        run_cfg = dataclasses.replace(cfg, cold_dropout=0.0) if no_drop else cfg
        name = f"MM-LightGCN ({kind}{', no dropout' if no_drop else ''})"
        return neural(kind, run_cfg, name, val, test, clip)[:2]
    raise ValueError(f"unknown model key {key!r}")


def save_embeddings(model: LightGCNRecommender, key: str) -> None:
    """Final user/item vectors for the demo app (test split order)."""
    out = RESULTS_DIR / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{key}.npz", users=model.user_vecs, items=model.item_vecs)


def save_per_user(per_user: dict, tag: str, key: str) -> None:
    """Per-customer metrics of one model, for the significance tests."""
    out = RESULTS_DIR / "per_user" / tag
    out.mkdir(parents=True, exist_ok=True)
    arrays = {f"{group}/{name}": np.asarray(values)
              for group, metrics in per_user.items() for name, values in metrics.items()}
    np.savez_compressed(out / f"{key}.npz", **arrays)


def split_names(candidates: str) -> tuple[str, str]:
    suffix = "" if candidates == "observed" else f"_{candidates}"
    return f"val{suffix}", f"test{suffix}"


def main() -> None:
    args = parse_args()
    cfg = dataclasses.replace(TrainConfig(), epochs=args.epochs, seed=args.seed)
    val, test = (load_split(PROCESSED_DIR, name) for name in split_names(args.candidates))
    needs_clip = any(k.startswith(("clipknn", "mm-", "hybrid")) for k in args.models)
    clip = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet") if needs_clip else None

    results, cache = [], {}
    for key in args.models:
        started = time.time()
        model, extra = build(key, cfg, val, test, clip, cache)
        result = evaluate(model, test, max_users=args.eval_users, per_user=True)
        save_per_user(result.pop("per_user"), args.tag, key)
        result.update(extra, key=key, candidates=args.candidates,
                      fit_eval_seconds=round(time.time() - started, 1))
        logging.info("%s -> %s", model.name, result["overall"])
        results.append(result)
        if isinstance(model, LightGCNRecommender):
            save_embeddings(model, key if args.candidates == "observed" else f"{key}_{args.candidates}")

    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {"config": dataclasses.asdict(cfg), "results": results}
    (RESULTS_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(payload, indent=2, default=float))
    (RESULTS_DIR / f"results_{args.tag}.md").write_text(results_table(results))
    print(results_table(results))


if __name__ == "__main__":
    np.seterr(divide="ignore", invalid="ignore")
    main()
