"""Interactive demo: purchase history, explained recommendations, like/dislike feedback.

Run:  streamlit run demo/app.py
Needs: data/processed/test_catalog, data/processed/clip_features.parquet,
       results/checkpoints/<model>_catalog.npz (written by scripts/run_experiments.py)

All models rank the whole catalog (105k articles), the strictest setting of the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]

from feedback import hybrid_rank, rank, reason, rocchio_update  # noqa: E402
from hmrec.config import IMAGE_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402
from hmrec.data.io import image_path, load_articles  # noqa: E402
from hmrec.data.split import COLD  # noqa: E402
from hmrec.data.store import load_split  # noqa: E402
from hmrec.features.clip_features import features_for_items  # noqa: E402

K = 12
SPLIT = "test_catalog"
IMAGE_DIM = 512                  # "both" features = [image | text]
DEFAULT_COLD_SLOTS = 1           # chosen on the validation split (see the report)
MAX_COLD_SLOTS = 4
DEMO_USERS = 300
HYBRID = "Hybrid: LightGCN + new-arrival slots"
MODELS = {  # label -> checkpoint
    HYBRID: "lightgcn",
    "LightGCN": "lightgcn",
    "MM-LightGCN (CLIP in the graph)": "mm-both",
}


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@st.cache_resource
def load_data():
    split = load_split(PROCESSED_DIR, SPLIT)
    features = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet")
    clip = normalize(features_for_items(features, split.items["article_id"].to_numpy(), "both")
                     .astype(np.float32))
    articles = load_articles(RAW_DIR).set_index("article_id")
    image_clip = normalize(clip[:, :IMAGE_DIM])   # photo-only similarity for the reasons
    return split, clip, image_clip, articles


@st.cache_resource
def load_checkpoint(name: str):
    ckpt = np.load(RESULTS_DIR / "checkpoints" / f"{name}_catalog.npz")
    return ckpt["users"], ckpt["items"]


def describe(articles: pd.DataFrame, article_id: int) -> str:
    """Short name such as "black dress"; falls back when the type is "Unknown"."""
    row = articles.loc[article_id]
    kind = next((str(row[col]).lower() for col in ("product_type_name", "product_group_name")
                 if str(row[col]).lower() not in ("unknown", "", "nan")), "item")
    return f"{row['colour_group_name'].lower()} {kind}"


def show_image(path: Path) -> None:
    """Show a product photo; a missing or unreadable file shows a placeholder instead."""
    try:
        st.image(Image.open(path), width="stretch")
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        st.markdown("*(no photo)*")


def feedback_button(column, label: str, state_key: str, item: int, key: str) -> None:
    if column.button(label, key=key):
        st.session_state[state_key] = st.session_state[state_key] + [item]
        st.rerun()


def show_items(items: list[int], split, articles, captions: list[str], key: str,
               with_buttons: bool = False) -> None:
    cols = st.columns(6)
    for n, (item, caption) in enumerate(zip(items, captions)):
        aid = int(split.items.at[item, "article_id"])
        with cols[n % 6]:
            show_image(image_path(IMAGE_DIR, aid))
            st.caption(f"**{articles.at[aid, 'prod_name']}**  \n{caption}")
            if with_buttons:
                left, right = st.columns(2)
                feedback_button(left, "👍", "liked", item, f"{key}-like-{item}")
                feedback_button(right, "👎", "disliked", item, f"{key}-dislike-{item}")


def pick_customer(split) -> int:
    only_new = st.sidebar.checkbox("Only customers who bought a new arrival next week",
                                   value=False)
    target = split.target
    if only_new:
        cold = split.items["group"].to_numpy() == COLD
        target = target[cold[target["item"].to_numpy()]]
    users = target["user"].drop_duplicates().head(DEMO_USERS).tolist()
    return st.sidebar.selectbox("Customer", users,
                                format_func=lambda u: split.users.at[u, "customer_id"][:12])


def recommend(model: str, cold_slots: int, user: int, history: list[int], split, clip) -> list[int]:
    """Top-K after applying the like/dislike feedback of this session."""
    user_vecs, item_vecs = load_checkpoint(MODELS[model])
    liked, disliked = st.session_state.liked, st.session_state.disliked
    seen = set(liked) | set(disliked)
    if model != HYBRID:
        user_vec = rocchio_update(user_vecs[user], item_vecs, liked, disliked)
        return rank(user_vec, item_vecs, K, exclude=seen)
    is_cold = split.items["group"].to_numpy() == COLD
    # never-sold items have no trained ID vector: their feedback only moves the CLIP profile
    warm_liked = [i for i in liked if not is_cold[i]]
    warm_disliked = [i for i in disliked if not is_cold[i]]
    user_vec = rocchio_update(user_vecs[user], item_vecs, warm_liked, warm_disliked)
    profile = rocchio_update(normalize(clip[history].mean(axis=0)), clip, liked, disliked)
    return hybrid_rank(user_vec, item_vecs, profile, clip, is_cold, K, cold_slots, exclude=seen)


def main() -> None:
    st.set_page_config(page_title="Style-aware fashion recommendation", layout="wide")
    st.title("Style-aware fashion recommendation")
    model = st.sidebar.selectbox("Model", list(MODELS))
    cold_slots = (st.sidebar.slider("New-arrival slots in the top 12", 0, MAX_COLD_SLOTS,
                                    DEFAULT_COLD_SLOTS) if model == HYBRID else 0)
    try:
        split, clip, image_clip, articles = load_data()
        load_checkpoint(MODELS[model])
    except FileNotFoundError as err:
        st.error(f"Missing file: {err}. Run the data and experiment scripts first.")
        return

    user = pick_customer(split)
    if st.session_state.get("user") != user:
        st.session_state.update(user=user, liked=[], disliked=[])
    if st.sidebar.button("Reset feedback"):
        st.session_state.update(liked=[], disliked=[])

    history = (split.train[split.train["user"] == user]
               .sort_values("t_dat", ascending=False)["item"].drop_duplicates().tolist())
    st.subheader(f"Purchase history ({len(history)} items, latest first)")
    show_items(history[:K], split, articles, [""] * K, "hist")

    recs = recommend(model, cold_slots, user, history, split, clip)
    groups = split.items["group"].to_numpy()
    say = lambda i: describe(articles, int(split.items.at[i, "article_id"]))
    reasons = [("🆕 " if groups[i] == COLD else "") + reason(i, history, image_clip, groups[i], say)
               for i in recs]
    st.subheader(f"Recommended for you — {len(st.session_state.liked)} likes, "
                 f"{len(st.session_state.disliked)} dislikes applied")
    show_items(recs, split, articles, reasons, "rec", with_buttons=True)

    bought_next = set(split.target.loc[split.target["user"] == user, "item"])
    hits = bought_next & set(recs)
    new_bought = sum(groups[i] == COLD for i in bought_next)
    st.sidebar.markdown(f"**Actually bought next week:** {len(bought_next)} items "
                        f"({new_bought} new arrivals)  \n**Hits in this list:** {len(hits)}")


if __name__ == "__main__":
    main()
