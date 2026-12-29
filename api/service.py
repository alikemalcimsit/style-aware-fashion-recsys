"""Recommendation service behind the mobile app: the demo's models without Streamlit.

The same rules as demo/app.py: three models rank the whole catalog, likes and dislikes
re-rank without retraining, and the slot hybrids keep the last places for never-sold items.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]

from feedback import reason, rocchio_update, slot_merge, top_k  # noqa: E402
from hmrec.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402
from hmrec.data.io import load_articles  # noqa: E402
from hmrec.data.split import COLD  # noqa: E402
from hmrec.data.store import load_split  # noqa: E402
from hmrec.features.clip_features import features_for_items  # noqa: E402
from hmrec.models.baselines import RepurchasePopular  # noqa: E402

K = 12
SPLIT = "test_catalog"
IMAGE_DIM = 512
HALF_LIFE_DAYS = 7
FEEDBACK_WEIGHT = 0.5
MAX_COLD_SLOTS = 4
MODELS = {
    "best": "Tekrar alım + yeni ürün yerleri",
    "hybrid": "LightGCN + yeni ürün yerleri",
    "lightgcn": "LightGCN",
}


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Request:
    user: int
    model: str = "best"
    cold_slots: int = 1
    liked: tuple[int, ...] = ()
    disliked: tuple[int, ...] = ()

    def validate(self, n_users: int) -> None:
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}; choose one of {list(MODELS)}")
        if not 0 <= self.user < n_users:
            raise ValueError(f"unknown customer {self.user}")
        if not 0 <= self.cold_slots <= MAX_COLD_SLOTS:
            raise ValueError(f"cold_slots must be between 0 and {MAX_COLD_SLOTS}")


class RecService:
    def __init__(self, split, clip: np.ndarray, articles: pd.DataFrame,
                 user_vecs: np.ndarray, item_vecs: np.ndarray):
        self.split, self.clip, self.articles = split, clip, articles
        self.image_clip = normalize(clip[:, :IMAGE_DIM])
        self.user_vecs, self.item_vecs = user_vecs, item_vecs
        self.groups = split.items["group"].to_numpy()
        self.is_cold = self.groups == COLD
        self.repurchase = RepurchasePopular(HALF_LIFE_DAYS).fit(split)
        self.histories = (split.train.sort_values("t_dat", ascending=False)
                          .drop_duplicates(["user", "item"]).groupby("user")["item"].apply(list))
        self.next_week = split.target.groupby("user")["item"].apply(set)

    @classmethod
    def load(cls) -> "RecService":
        split = load_split(PROCESSED_DIR, SPLIT)
        features = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet")
        clip = normalize(features_for_items(features, split.items["article_id"].to_numpy(), "both")
                         .astype(np.float32))
        ckpt = np.load(RESULTS_DIR / "checkpoints" / "lightgcn_catalog.npz")
        return cls(split, clip, load_articles(RAW_DIR).set_index("article_id"),
                   ckpt["users"], ckpt["items"])

    def customers(self, limit: int, only_new: bool = False) -> list[dict]:
        target = self.split.target
        if only_new:
            target = target[self.is_cold[target["item"].to_numpy()]]
        users = target["user"].drop_duplicates().head(limit).tolist()
        return [{"user": int(u), "id": self.split.users.at[u, "customer_id"][:12],
                 "purchases": len(self.history(u))} for u in users]

    def history(self, user: int) -> list[int]:
        return self.histories.get(user, [])

    def item(self, item: int, caption: str = "") -> dict:
        aid = int(self.split.items.at[item, "article_id"])
        row = self.articles.loc[aid]
        return {"item": int(item), "article_id": aid, "name": str(row["prod_name"]),
                "type": str(row["product_type_name"]), "colour": str(row["colour_group_name"]),
                "is_new": bool(self.is_cold[item]), "reason": caption}

    def describe(self, item: int) -> str:
        row = self.articles.loc[int(self.split.items.at[item, "article_id"])]
        kind = next((str(row[c]).lower() for c in ("product_type_name", "product_group_name")
                     if str(row[c]).lower() not in ("unknown", "", "nan")), "item")
        return f"{row['colour_group_name'].lower()} {kind}"

    def rank(self, req: Request) -> list[int]:
        liked, disliked = list(req.liked), list(req.disliked)
        seen = set(liked) | set(disliked)
        history = self.history(req.user)
        base = normalize(self.clip[history].mean(axis=0)) if history else np.zeros(self.clip.shape[1])
        profile = rocchio_update(base, self.clip, liked, disliked)
        if req.model == "best":
            scores = self.repurchase.score(np.array([req.user]))[0]
            if seen:
                shift = rocchio_update(np.zeros(self.clip.shape[1]), self.clip, liked, disliked)
                scores = scores + FEEDBACK_WEIGHT * (self.clip @ shift)
            return slot_merge(scores, profile, self.clip, self.is_cold, K, req.cold_slots, seen)
        warm_liked = [i for i in liked if not self.is_cold[i]]
        warm_disliked = [i for i in disliked if not self.is_cold[i]]
        user_vec = rocchio_update(self.user_vecs[req.user], self.item_vecs, warm_liked, warm_disliked)
        scores = self.item_vecs @ user_vec
        if req.model == "lightgcn":
            return top_k(scores, K, seen)
        return slot_merge(scores, profile, self.clip, self.is_cold, K, req.cold_slots, seen)

    def recommend(self, req: Request) -> dict:
        req.validate(len(self.split.users))
        history = self.history(req.user)
        recs = self.rank(req)
        fallback = ("Geçen haftanın çok satanı" if req.model == "best"
                    else "Senin gibi alışveriş yapanlar bunu seviyor")
        bought = self.next_week.get(req.user, set())
        items = [self.item(i, reason(i, history, self.image_clip, self.groups[i], self.describe,
                                     fallback=fallback)) | {"bought_next_week": i in bought}
                 for i in recs]
        return {"model": MODELS[req.model], "items": items,
                "bought_next_week": len(bought), "hits": len(bought & set(recs))}
